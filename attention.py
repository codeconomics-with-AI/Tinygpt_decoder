import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, TYPE_CHECKING

# Import is only active for type checkers, not at runtime to avoid cyclic imports
if TYPE_CHECKING:
    from .model import TransformerConfig

class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention with optional Grouped Query Attention (GQA):
    - Splits hidden states into multiple attention heads for parallel processing
    - Queries always use the predefined number of heads
    - Keys/values may use fewer heads with GQA to reduce memory, so if the number of KV heads is
      less than the number of query heads, the same K/V heads are shared across groups of query heads
    - Applies causal masking to prevent attending to future tokens
    - Optionally masks out padding tokens
    - Concatenates head outputs and projects them back to the hidden dimension
    """

    # Initialize the module with the given Transformer configuration
    # cfg (TransformerConfig): configuration object holding model hyperparameters
    def __init__(self, cfg: "TransformerConfig"):
        super().__init__()
        # Save the entire configuration object for later reference
        self.cfg = cfg
        # Model hidden dimension (embedding size)
        self.hid_dim = cfg.hid_dim
        # Number of attention heads used in multi-head attention
        self.num_heads = cfg.num_heads
        # Number of key/value heads for Grouped Query Attention (GQA)
        # To behave like standard MHA, cfg.num_kv_heads should be set equal to cfg.num_heads explicitly 
        self.num_kv_heads = cfg.num_kv_heads
        # Dimension of each attention head (must divide hid_dim evenly)
        self.head_dim = cfg.hid_dim // cfg.num_heads
        # Scaling factor for attention scores to prevent softmax values from becoming too sharp
        self.scale = self.head_dim ** -0.5
        
        # Linear layer that transforms input embeddings (input shape: (B, S, H)) into per-head query vectors (output shape: (B,S,num_heads*head_dim))
        self.q_proj = nn.Linear(cfg.hid_dim, self.num_heads * self.head_dim, bias=False)

        # Linear layer that transforms input embeddings (input shape: (B, S, H)) into keys and values in a single pass (output shape: (B,S, 2 * num_kv_heads * head_dim) 
        # to split them later into K and V
        self.kv_proj = nn.Linear(cfg.hid_dim, 2 * self.num_kv_heads * self.head_dim, bias=False)
        
        # Final linear layer to merge information from all heads back into the model's hidden space. Input is concatenated head outputs (shape: B, S, H)
        # Output shape is also (B, S, H)
        self.out = nn.Linear(cfg.hid_dim, cfg.hid_dim, bias=False)
        # Initialize Dropout to apply it:
        # - after softmax attention weights
        # - after the final output projection
        self.dropout = nn.Dropout(cfg.dropout)

        # Create an upper-triangular mask of shape (max_seq_len, max_seq_len)
        # torch.ones(...): creates full matrix of ones
        # torch.triu(..., diagonal=1): keeps only entries above the main diagonal (future positions) as 1, others as 0
        mask = torch.triu(torch.ones(cfg.max_seq_len, cfg.max_seq_len), diagonal=1)
        # Store the causal mask with boolean values (True = mask out (future tokens), False = keep) as a non-trainable buffer so it is not updated by the optimizer
        # persistent=False: avoids writing it into state_dict checkpoints so it could be always recomputed
        self.register_buffer("causal_mask", mask.bool(), persistent=False)
    
    # Forward pass;
    # x: input tensor with shape (B, S, H), where B = batch size, S = sequence length, H = model hidden size
    # attn_mask: masks out padding positions (is optional)
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Extract the actual batch size (B), sequence length (S) and hidden size (H) from the input tensor
        B, S, H = x.size()
        
        # Apply linear layer to transform input embeddings (input shape: (B, S, H)) into per-head query vectors (output shape: (B,S,num_heads*head_dim))
        q = self.q_proj(x)  
        
        # Apply linear layer to transform input embeddings (input shape: (B, S, H)) into keys (K) and values (V) in a single pass (output shape: (B,S, 2 * num_kv_heads * head_dim) 
        # to split them later into K and V
        kv = self.kv_proj(x)  
        
        # Split the concatenated keys(K) and values(V) tensor into separate key and value tensors
        # Each tensor gets size (B, S, num_kv_heads*head_dim)
        k, v = kv.split(self.num_kv_heads * self.head_dim, dim=-1)
        
        # Reshape queries into per-head format
        # Output shape is (B, S, num_heads, head_dim)
        q = q.view(B, S, self.num_heads, self.head_dim)
        
        # Reshape keys into per-head format with respect to number of key/value heads
        # Output shape is (B, S, num_kv_heads, head_dim)
        k = k.view(B, S, self.num_kv_heads, self.head_dim)
        
        # Reshape values into per-head format with respect to number of key/value heads
        # Output shape is (B, S, num_kv_heads, head_dim)
        v = v.view(B, S, self.num_kv_heads, self.head_dim)

        # If Grouped Query Attention is applied, repeat KV heads to match number of Q heads
        if self.num_kv_heads != self.num_heads:
            # Compute how many Q heads share the same KV head
            # num_heads must be divisible by num_kv_heads, so each KV head is shared across 'group' query heads
            group = self.num_heads // self.num_kv_heads
            # Repeat each K/V head 'group' times along the head dimension (dim=2)
            # Output shape for each k and v is (B, S, num_heads, head_dim)
            k = k.repeat_interleave(group, dim=2)
            v = v.repeat_interleave(group, dim=2)

        # Compute raw attention scores between queries (Q with shape) and keys (K)
        # Q has shape (B, T, H, d), where B - batch size, T - number of query tokens, H - number of attention heads, d - head dimension (features per head)
        # k has shape (B, S, H, d), where B - batch size, S = number of key tokens, H = number of attention heads, d = head dimension
        # "bthd,bshd->bhts": dot product over d
        # Output is tensor with shape: (B, H, T, S), so each query compares with all keys and it is scaled by 1/sqrt(d) to keep values stable and avoid overly sharp softmax
        scores = torch.einsum("bthd,bshd->bhts", q, k) * self.scale
        
        # Apply causal mask to prevent attending to future tokens
        # causal_mask[:S, :S]: mask from buffer with True above the diagonal, describing disallowed attention positions
        # unsqueeze(0).unsqueeze(0): reshape to (1, 1, S, S) for broadcasting
        causal = self.causal_mask[:S, :S].unsqueeze(0).unsqueeze(0)
        
        # Use the lowest representable value for this dtype (very large negative number) so masked positions receive near-zero probability after softmax
        mask_val = torch.finfo(scores.dtype).min
        
        # masked_fill(..., mask_val): sets disallowed positions (True values from causal mask) to very large negative number
        scores = scores.masked_fill(causal, mask_val)

        # If a padding mask (attn_mask) is provided, block attention to pad tokens
        # attn_mask: mask with shape (B, S) where 1 - real token (keep), 0 - pad (mask out)
        # unsqueeze(1).unsqueeze(2): reshape to (B, 1, 1, S) so it broadcasts over (B, H, T, S)
        # masked_fill(..., mask_val): sets pad positions to very large negative number to get 0 probability after softmax and avoid potential NaN
        if attn_mask is not None:
            key_mask = (attn_mask == 0).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(key_mask, mask_val)
        
        # Convert scores into probabilities with softmax over last dim (keys S), so weights across keys sum to 1
        attn = F.softmax(scores, dim=-1)
        # Apply dropout to attention weights
        attn = self.dropout(attn)

        # Compute weighted sum of values (V) using attention weights
        # attn has shape (B, H, T, S), where B - batch size, H - number of attention heads, T - number of query tokens, S - number of key tokens
        # V has shape (B, S, H, d), where B - batch size, S - number of key tokens, H - number of attention heads, d - head dimension (features per head)
        # "bhts,bshd->bthd": Performs a weighted sum over key positions S, combining values according to attention weights for each head
        # Output shape (B, T, H, d), the attended value vectors for each query
        out = torch.einsum("bhts,bshd->bthd", attn, v)
        
        # Flatten heads back into one hidden vector per token due to reshape from (B, T, num_heads, head_dim) into (B, T, hid_dim)
        # .contiguous(): ensure memory layout is correct for .view
        out = out.contiguous().view(B, S, H)

        # Project information from all concatenated heads back into the model's hidden space 
        out = self.out(out)
        # Apply dropout after output projection (regularization)
        out = self.dropout(out)

        # If an attention mask is provided, multiply output by mask to zero-out results at padded positions to ensure that model does not propagate information from <PAD> tokens
        # attn_mask: mask with shape (B, S) where 1 - real token (keep), 0 - pad (mask out)
        # .unsqueeze(-1): reshape mask to (B, S, 1) so it can broadcast over hidden dimension
        if attn_mask is not None:
            out = out * attn_mask.unsqueeze(-1).type_as(out)

        return out