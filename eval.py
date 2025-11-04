import math, torch
import torch.nn.functional as F
from typing import Optional, Union, List
from .model import TinyGPT

def evaluate_loop(model: TinyGPT, val_loader, device):
    """
    Function to evaluate the TinyGPT model on validation data.
    
    Args:
        model: the trained model to evaluate
        val_loader: DataLoader providing batches of validation data
        device: CPU or GPU as computation device to run evaluation on
    
    Returns:
        val_loss: average cross-entropy loss over all tokens in the validation set
        perpl: perplexity computed to measure how well the model predicts tokens, is capped to avoid overflow
    """
    # Switch the model to evaluation mode
    model.eval()

    # Initialize accumulators for total loss and token count
    total_loss, total_tokens = 0.0, 0

    # Disable gradient computation during evaluation to save memory and speed up inference
    with torch.no_grad():
        # Iterate over validation batches
        for batch in val_loader:
            # Move batch tensors to the evaluation device
            batch = {k: v.to(device) for k, v in batch.items()}
            # Forward pass through the model
            out = model(batch)
            # Extract average cross-entropy loss per token for this batch
            cross_entr_loss = out["cross_entropy_loss"]

            # Count the number of valid (non-padding) tokens using the attention mask
            valid_tokens = batch["attention_mask"].sum().item()

            # Accumulate total weighted loss and token count
            total_loss += cross_entr_loss.item() * valid_tokens
            total_tokens += valid_tokens

    # Compute average validation loss per token
    val_loss = total_loss / max(1, total_tokens)
    # Compute perplexity with clipping at 20 to prevent overflow
    perpl = math.exp(min(20, val_loss))
    return val_loss, perpl


#def generate_text_batch(model: TinyGPT, tokenizer, prompts: Union[str, List[str]], max_new_tokens: int = 50, temperature: float = 1.0,
#                        top_k: Optional[int] = None, top_p: Optional[float] = None, eos_token_id: Optional[int] = None,):
@torch.no_grad()                
def generate_text_batch(model: TinyGPT, tokenizer, prompts, max_new_tokens: int = 50,
                        temperature: float = 1.0, top_k: Optional[int] = None,
                        top_p: Optional[float] = None, eos_token_id: Optional[int] = None,
                        repetition_penalty: float = 1.15):
    """
    Function to generate text from a trained model given input prompts.

    Args:
        model: model used for text generation
        tokenizer: tokenizer to convert text to input ids and back to text
        prompts: initial text prompts to condition the generation. Can be a single prompt (str) or a batch of prompts (List[str])
        max_new_tokens: maximum number of tokens to generate
        temperature: temperature to control randomness before converting logits to probabilities. Higher values (>1) make sampling more random; lower (<1) make it more deterministic
        top_k: optional parameter to restrict sampling to the top-k most probable tokens
        top_p: optional parameter for top-p sampling, restricts sampling to smallest set of tokens whose cumulative probability ≥ p
        eos_token_id: optional end-of-sequence token id. If None, default is tokenizer.eos_token_id

    Returns:
        If input was a single string, function returns generated continuation as a string
        If input was a list of strings, function returns list of continuations, one for each prompt
    """
    # Switch the model to evaluation mode
    model.eval()
    # Extract the device where the model’s parameters are located
    device = next(model.parameters()).device
    
    # Check if the input is a single string prompt
    is_single = isinstance(prompts, str)
    # If the input is a single string prompt, wrap it into a list so the function can process everything as a batch
    if is_single:
        prompts = [prompts]

    # Retrieve the maximum sequence length supported by the model from its configuration
    max_len = model.cfg.max_seq_len

    # Tokenize all prompts together into a batch
    # return_tensors="pt": return PyTorch tensors for the tokenized prompts
    # padding=True: pad shorter prompts to the length of the longest one so all sequences in the batch have equal length
    # truncation=True: cut off prompts that are longer than max_len
    # max_length=max_len: ensure no sequence exceeds the model’s maximum length
    batch = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)

    # Extract token ids tensor from the batch and move it to the model’s device (CPU or GPU)
    input_ids = batch["input_ids"].to(device)

    # Extract the current attention mask from the batch ( 1 is real tokens, 0 is padding) and move it to the correct device.
    attention_mask = batch["attention_mask"].to(device)
    
    # Compute the length of each original prompt
    # .sum(dim=1): counts real tokens per sequence. Output shape (B,)
    # .to(torch.long): make sure that prompt_lens has integer type to use it as an index later
    prompt_lens = attention_mask.sum(dim=1).to(torch.long)

    # Define number of prompts in the batch
    B = input_ids.size(0)
    # Use eos_token_id if it was explicitly provided, otherwise fall back to tokenizer’s eos_token_id
    eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)

    # Boolean mask to keep track of which sequences have already finished 
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    # Loop for at most max_new_tokens generation steps
    for step in range(max_new_tokens):
        # Stop early if max sequence length was achieved or all sequences finished (every element in finished is True)
        if input_ids.size(1) >= max_len or finished.all():
            break
        
        # Forward pass through the model with current input_ids and attention_mask
        out = model({"input_ids": input_ids, "labels": None, "attention_mask": attention_mask})

        # For each sequence in the batch, compute the index of its last real (non-padded) token
        # attention_mask.sum(dim=1): gives length of real tokens for each row
        # subtract 1: gets the zero-based index of the last valid token
        # torch.clamp(...): ensures no negative index if a sequence is fully padded
        last_idx = torch.clamp(attention_mask.sum(dim=1) - 1, min=0)
        
        # For each sequence in the batch, select logits at its last valid token position. Output shape is (batch_size, vocab_size)
        # out["logits"]: extract the logits
        # torch.arange(B, device=device): creates row indices [0, B-1] for all sequences
        # last_idx: gives column index for last real token per sequence
        logits = out["logits"][torch.arange(B, device=device), last_idx, :]

        # Apply repetition penalty to reduce the chance of re-using already generated tokens
        if repetition_penalty and repetition_penalty > 1.0:
            for i in range(B):
                # Tokens seen so far in this sequence exclude right-padding using its current real length)
                seen = input_ids[i, :attention_mask[i].sum().long()]
                # If nothing has been generated/seen yet, skip 
                if seen.numel() == 0:
                    continue
                # Consider unique seen token IDs, because in this case penalty is token-wise and not frequency-weighted
                uniq = torch.unique(seen)
                # Logits for the i-th sequence (shape: [vocab_size])
                i_logit = logits[i]
                # Identify which of those unique tokens currently have positive logits
                pos = i_logit[uniq] > 0
                # For positive logits divide by the penalty to reduces their value for their lower probability
                i_logit[uniq[pos]]  = i_logit[uniq[pos]]  / repetition_penalty
                # For negative logits multiply by the penalty to push them further negative for their lower probability
                i_logit[uniq[~pos]] = i_logit[uniq[~pos]] * repetition_penalty
                # Write adjusted logits back
                logits[i] = i_logit
        
        # Adjust logits by temperature to control randomness:
        # Lower temperature (<1) sharpens the distribution, making predictions more deterministic
        # Higher temperature (>1) flattens the distribution, making predictions more random
        # max(1e-8, temperature) is used to avoid division by zero
        logits = logits / max(1e-8, temperature)
        
        # Convert logits to probabilities
        probs = F.softmax(logits, dim=-1)

        # Based on the function parameters, choose the sampling strategy
        # to determine the next token from the probability distribution
        # Condition for Top-k sampling
        if top_k is not None:
            # Keep only the k tokens with the highest probabilities for each sequence across vocab dimension
            # top_probs: probabilities of the top-k most likely tokens. Shape is (batch_size, k)
            # top_idx: vocabulary ids of those tokens. Shape is (batch_size, k)
            top_probs, top_idx = torch.topk(probs, top_k, dim=-1)
            # For each sequence (prompt) in batch, sample one index from the top-k probabilities
            # using multinomial sampling
            sampled_in_top = torch.multinomial(top_probs, 1)
            # Map sampled indices back to vocabulary ids
            # top_idx.gather(...): picks the sampled indices from top_idx. Shape is (batch_size,1)
            # squeeze(1): removes the extra dimension to create final shape (batch_size,)
            next_tokens = top_idx.gather(1, sampled_in_top).squeeze(1)

        # Condition for Top-p sampling
        elif top_p is not None:
            # Sort tokens by probability across vocab dimension in descending order
            # sorted_probs: sorted probabilities. Shape (batch_size, vocab_size)
            # sorted_idx: corresponding vocab indices. Shape (batch_size, vocab_size)
            sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
            # Compute cumulative probability for sorted tokens across vocab dimension
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            # Mask out tokens once cumulative probability exceeds top-p threshold
            mask = cumulative > top_p
            # Shift mask so that the cutoff token itself is still included,
            # and only tokens strictly after the cutoff are excluded
            mask[:, 1:] = mask[:, :-1].clone()
            mask[:, 0] = False
            # Zero out probabilities of tokens outside the top-p set
            filtered = sorted_probs.masked_fill(mask, 0.0)

            # For each sequence (prompt) in batch, sample one index from the top-p probabilities
            # using multinomial sampling
            sampled = torch.multinomial(filtered + 1e-12, 1)
            # Map sampled indices back to vocabulary ids
            # sorted_idx.gather(...): picks the sampled indices from sorted_idx. Shape is (batch_size,1)
            # squeeze(1): removes the extra dimension to create final shape (batch_size,)
            next_tokens = sorted_idx.gather(1, sampled).squeeze(1)
            
        # Condition for greedy decoding
        else:
            # Take the single most probable token across vocab dimension. Output shape is (batch_size,)
            next_tokens = torch.argmax(probs, dim=-1)

        # If eos is defined, override next_tokens for already finished sequences with end-of-sequence token
        if eos is not None:
            next_tokens = torch.where(finished, torch.full_like(next_tokens, eos), next_tokens)

        # Append next tokens to input_ids for each sequence
        input_ids = torch.cat([input_ids, next_tokens.unsqueeze(1)], dim=1)
        
        # Create a new mask column for the token generated during this step:
        # If a sequence is already finished, put 0  to ignore this new placeholder token
        # If a sequence is still active, put 1. So the new token is real and should be attended
        new_mask_col = torch.where(finished, torch.zeros_like(next_tokens), torch.ones_like(next_tokens))
        
        # Append the new mask column to the end of the attention_mask, so it grows by one position and stays the same length as input_ids.
        attention_mask = torch.cat([attention_mask, new_mask_col.unsqueeze(1)], dim=1)

        # Update the finished mask. 
        # Keep sequences already finished and mark new ones as finished if the predicted token is eos
        if eos is not None:
            finished = finished | (next_tokens == eos)

    # Initialize Python list to hold the decoded continuations for each sequence in the batch
    continuations: List[str] = []
    # Loop over each sequence in the batch
    for i in range(B):
        # Slice the generated sequence to only include tokens after the original prompt
        # input_ids[i]: the full sequence of token ids for the i-th sample
        # prompt_lens[i]: number of tokens in the original prompt
        cont_ids = input_ids[i, prompt_lens[i]:]
        # Decode the continuation token ids back into a string
        # .tolist(): converts tensor to Python list
        # skip_special_tokens=True: removes PAD, EOS or other special tokens
        continuations.append(tokenizer.decode(cont_ids.tolist(), skip_special_tokens=True))
    
    # If the input was a single string, return just that continuation as a string,
    # otherwise return a list of continuations, one for each prompt
    return continuations[0] if is_single else continuations