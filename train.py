import os, math, torch
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from .model import TinyGPT, TransformerConfig
from .eval import evaluate_loop

torch.set_float32_matmul_precision("high")

def cosine_warmup_lambda(step: int, warmup: int, total_steps: int):
    """
    Learning rate schedule with two phases:
    - Linear warmup: learning rate multiplier increases linearly from 0 to 1 during the warmup steps
    - Cosine decay: once the warmup threshold is passed, learning rate multiplier decreases smoothly from 1 to 0 until reaching `total_steps`
    
    Args:
        step: current training step, which is increased once per batch update
        warmup: number of steps for linear warmup before cosine decay starts
        total_steps: total number of training steps across the schedule

    Returns:
        Multiplier in the range from 0 to 1 applied to the base learning rate
    """
    # Warmup phase to linearly increase the learning rate multiplier from 0 to 1 over the warmup steps
    if step < warmup:
        return float(step) / max(1, warmup)
    
    # Once the warmup threshold is passed, compute normalized progress from 0 to 1, which is then used to calculate the cosine decay
    progress = (step - warmup) / max(1, total_steps - warmup)
    
    # Compute and return the cosine-decayed multiplier, which smoothly decreasing from 1 to 0
    return 0.5 * (1.0 + math.cos(math.pi * progress))

def train(cfg: TransformerConfig, train_loader, val_loader, save_dir="./checkpoints", max_steps=10_000, metric_print_freq=100, eval_freq=1000,
          lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, grad_clip=1.0, warmup=1000):
    """
    Training loop for the TinyGPT model with optimizer, learning rate scheduling, 
    mixed precision support, gradient clipping, and periodic evaluation.

    Args:
        cfg (TransformerConfig): configuration object holding model hyperparameters
        train_loader: DataLoader that provides batches of training data
        val_loader: DataLoader that provides batches of validation data
        save_dir: directory where checkpoints and logs are saved
        max_steps: maximum number of training steps (batches) to run
        metric_print_freq: frequency (in steps) for printing training statistics
        eval_freq: frequency (in steps) for running validation and saving checkpoints
        lr: base learning rate for the optimizer
        betas: coefficients used for computing running averages of gradients in AdamW
        weight_decay: weight decay applied by AdamW optimizer
        grad_clip: maximum gradient norm for clipping to prevent exploding gradients
        warmup: number of warmup steps for linear learning rate increase before cosine decay starts

    Returns:
        None. Function saves model checkpoints and logs training/validation metrics
    """
    # Select GPU as the computing device if available, otherwise fall back to CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create directory for saving checkpoints and metrics if it does not exist
    os.makedirs(save_dir, exist_ok=True)

    # Initialize TensorBoard SummaryWriter to record metrics during training
    writer = SummaryWriter(log_dir=os.path.join(save_dir, "tb"))

    # Instantiate the TinyGPT model with provided configuration and move it to selected device
    model = TinyGPT(cfg).to(device)

    # Split parameters into two groups for AdamW:
    # - decay: weights that should receive weight decay for regularization
    # - no_decay: parameters that should not receive weight decay (biases, norms, embeddings, tied output head)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        # Skip frozen parameters
        if not p.requires_grad:
            continue
        # Add next parameters to no_decay group to prevent their harm training quality, because weight decay is meant to regularize large weight matrices:
        # p.ndim == 1: 1D params
        # n.endswith(".bias"): bias terms
        # "norm": any normalization parameters
        # "tok_emb": token embedding matrix
        # "vocab_size_vec": output projection 
        if (p.ndim == 1 or n.endswith(".bias") or "norm" in n.lower() or "tok_emb" in n or "vocab_size_vec" in n):
            no_decay.append(p)
        else:
            # All other weight matrices, like Linear weights, get weight decay
            decay.append(p)
    
    # Create optimizer parameter groups with appropriate decay settings
    param_groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    # Initialize AdamW optimizer with decoupled weight decay applied only to the decay group
    optimizer = AdamW(param_groups, lr=lr, betas=betas)

    # Define the total number of training steps used for learning rate scheduling
    total_steps = max_steps

    # Initialize learning rate scheduler with warmup followed by cosine decay
    # LambdaLR: allows defining a custom multiplier function for learning rate updates
    # cosine_warmup_lambda: custom function that implements linear warmup + cosine decay
    scheduler = torch.optim.lr_scheduler.LambdaLR( optimizer, lr_lambda=lambda s: cosine_warmup_lambda(s, warmup, total_steps))
    
    # Global step counter to keep track of how many batches/optimizer updates have been completed
    global_step = 0

    # Initialize epoch counter which increases after each full pass through the dataset
    epoch = 0

    # Training loop until the maximum number of global steps is reached
    while global_step < max_steps:
        # Iterate through batches from the DataLoader with a tqdm progress bar, which shows the current epoch index
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            # Put the model into training mode
            model.train()
            # Move all tensors in the current batch to the selected device (CPU or GPU)
            batch = {k: v.to(device) for k, v in batch.items()}
            # Initialize optimizer to reset gradients from the previous training step
            # set_to_none=True: each gradienrs is set to None instead of being filled with zeros for saving memory and improving performance
            optimizer.zero_grad(set_to_none=True)
            
            # Check whether CUDA is available for mixed-precision training.
            use_cuda = torch.cuda.is_available()

            # Enable automatic mixed precision (AMP) for the forward pass
            # If CUDA is  available and GPU will be used as device, some operations will be run in bfloat16 when it is safe for speed/memory efficiency
            # and automatically fall back to float32 for numerically sensitive operations, like softmax or layer norm, to maintain stability
            # If CUDA is unavailable and CPU is used as device, autocast is disabled, and all computations stay in float32
            with torch.autocast(device_type=('cuda' if use_cuda else 'cpu'), dtype=(torch.bfloat16 if use_cuda else torch.float32), enabled=use_cuda):
                # Forward pass through the model to compute outputs
                out = model(batch)
                # Extract total training loss for backpropagation
                loss = out["loss"]
                # Extract cross-entropy loss for reporting and perplexity computation
                cross_entr  = out["cross_entropy_loss"]
    
            # Backpropagation step to compute gradients of the loss with respect to model parameters
            loss.backward()
    
            # Gather all gradient tensors from model parameters that actually received gradients (non-None gradients)
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            # If any gradients exist:
            # torch.norm(...): computes the overall L2 norm across all parameter gradients
            # writer.add_scalar(...): logs this value to TensorBoard to monitor training stability, helping detect exploding or vanishing gradients
            if grads:
                total_grad_norm = torch.norm(torch.stack([g.norm() for g in grads]))
                writer.add_scalar("train/grad_total_norm", total_grad_norm.item(), global_step)
    
            # Clip gradients so their global norm does not exceed grad_clip to prevent exploding gradients by scaling them down 
            # proportionally if gradients are too large
            clip_grad_norm_(model.parameters(), grad_clip)
    
            # Apply optimizer step
            optimizer.step()

            # Update the learning rate according to warmup and cosine schedule
            scheduler.step()
            
            # Increment global step counter after completing one optimizer update
            global_step += 1
    
            # Log training losses to TensorBoard
            writer.add_scalar("train/loss_total", loss.item(), global_step)
            writer.add_scalar("train/ce_loss", cross_entr.item(), global_step)
    
            # Compute perplexity to measure how well the model predicts tokens
            # min(20, ce.item()): caps the exponent input to avoid numerical overflow when cross-entropy is large
            perpl = math.exp(min(20, cross_entr.item()))
            # Log perplexity to TensorBoard
            writer.add_scalar("train/perpl", perpl, global_step)
    
            # Print training metrics every `metric_print_freq` steps
            if global_step % metric_print_freq == 0:
                print(f"[Step {global_step}] Train loss {loss.item():.4f} | Train cross entropy  {cross_entr.item():.4f} | "
                      f"Train perplexity {perpl:.2f} | Learning rate {scheduler.get_last_lr()[0]:.6f}")
    
             # Run validation and save a checkpoint every `eval_freq` steps
            if global_step % eval_freq == 0:
                # Evaluate the model on validation data
                val_loss, val_perpl = evaluate_loop(model, val_loader, device)

                # Log validation loss and perplexity to TensorBoard
                writer.add_scalar("val/loss", val_loss, global_step)
                writer.add_scalar("val/perpl", val_perpl, global_step)

                 # Print validation metrics to console
                print(f"[Step {global_step}] Validation loss {val_loss:.4f} | Validation perplexity {val_perpl:.2f}")
                # Save a model checkpoint at this step
                torch.save(model.state_dict(), os.path.join(save_dir, f"model_{global_step}.pt"))
            # If the maximum number of steps is reached, final model checkpoint will be saved and training loop will break out
            if global_step >= max_steps:
                torch.save(model.state_dict(), os.path.join(save_dir, f"model_final.pt"))
                break
        # Increment epoch counter after completing one full pass over the training data
        epoch += 1
    
    # Close the TensorBoard writer to flush all buffered logs to disk
    writer.close()