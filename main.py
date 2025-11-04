import argparse
from .model import TransformerConfig, TinyGPT
from .data import build_tokenizer, build_dataloaders
from .train import train as train_loop
from .eval import generate_text_batch
import torch

def build_cfg_from_args(args, tokenizer):
    """
    Build a TransformerConfig object from parsed command-line arguments and tokenizer

    Arguments:
    - args: object returned by argparse containing all command-line parameters
    - tokenizer: tokenizer object

    Returns:
        Configuration object with model hyperparameters
    """

    # Use tokenizer's pad_token_id unless user overrides via pad_id
    pad_id = tokenizer.pad_token_id if args.pad_id is None else args.pad_id

    # If the number of key/value heads for Grouped Query Attention isn’t provided, fall back to num_heads so it behaves like regular multi-head attention 
    num_kv = args.num_kv_heads if args.num_kv_heads is not None else args.num_heads

    # Construct and return the TransformerConfig from command-line arguments
    return TransformerConfig(
        vocab_size=len(tokenizer),
        max_seq_len=args.max_seq_len,
        hid_dim=args.hid_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        feed_forw_dim=(4 * args.hid_dim)
            if args.feed_forw_dim is None else args.feed_forw_dim,
        dropout=args.dropout,
        norm_type=args.norm_type,
        lay_norm=args.lay_norm,
        activation=args.activation,
        use_atten_resid=args.use_atten_resid,
        pad_id=pad_id,
        num_kv_heads=num_kv,
        moe_num_experts=args.moe_num_experts,
        moe_top_k=args.moe_top_k,
        moe_aux_loss_coef=args.moe_aux_loss_coef,
    )

def parse_args():
    """
    Parse command-line arguments for model to define two subcommands:
    - train: run a full training loop
    - generate: load a checkpoint and generate text

    Returns:
        Parsed arguments
    """
    # Initialize root command-line interface parser
    p = argparse.ArgumentParser()

    # Create subcommands ('train', 'generate')
    sub = p.add_subparsers(dest="cmd", required=True)

    # Helper to add arguments common to both subcommands
    def shared(pp):

        # Maximum sequence length of tokens per example after padding/truncation that the model can process
        pp.add_argument("--max-seq-len", type=int, default=128, help="Maximum tokens per example after padding/truncation")
    
        # Hidden dimension size for embeddings, attention and FFN
        pp.add_argument("--hid-dim", type=int, default=256, help="Model width (embedding/hidden size)")
    
        # Number of attention heads in multi-head self-attention
        pp.add_argument("--num-heads", type=int, default=4, help="Number of attention heads")
    
        # Number of stacked Transformer decoder blocks
        pp.add_argument("--num-layers", type=int, default=4, help="Number of decoder blocks")
    
        # Feed-forward layer hidden size
        pp.add_argument("--feed-forw-dim", type=int, default=None, help="FFN hidden size. if None, set to 4 * hid_dim")
    
        # Dropout rate applied to embeddings, attention and FFN
        pp.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    
        # Type of normalization to use ("layernorm" by default or "rmsnorm")
        pp.add_argument("--norm-type", type=str, choices=["layernorm", "rmsnorm"], default="layernorm", help="Choose normalization variant: 'layernorm' or 'rmsnorm'")
    
        # Placement of normalization relative to sublayers:
        # 'pre': normalize inputs before attention/FFN (pre-norm). It is used by default
        # 'post': normalize outputs after residual addition (post-norm)
        pp.add_argument("--lay-norm", type=str, choices=["pre", "post"], default="pre", help="LayerNorm placement: 'pre' or 'post'")
    
        # Activation function in the FFN ("swiglu" by default or "relu")
        pp.add_argument( "--activation", type=str, choices=["relu", "swiglu"], default="swiglu", help="FFN activation: 'relu' or 'swiglu'")
    
        # Whether to use residual around attention 
        # True: gets output = input + attention output
        # False: gets output = attention output)
        # This flag toggles only the attention residual. The FFN residual is always on 
        pp.add_argument("--no-atten-resid", action="store_false", dest="use_atten_resid",help="Disable residual connection around self-attention, which by default is enabled")
    
        # Token ID used for padding ignored in loss computation.
        # If None, its value should be set from tokenizer.pad_token_id
        pp.add_argument("--pad-id", type=int, default=None, help="Token ID for padding ignored in loss. If None, set from tokenizer.pad_token_id")
        
        # Number of key/value heads for Grouped Query Attention (GQA). If None, it defaults to num_heads and behaves like standard MHA
        pp.add_argument("--num-kv-heads", type=int, default=None, help="Number of key/value heads for Grouped Query Attention. If None, it defaults to num_heads and behaves like standard MHA")
    
        # Number of experts in the sparse MoE feed-forward layer.
        # If set to 0, MoE is disabled and the standard dense FFN will be used instead
        pp.add_argument("--moe-num-experts", type=int, default=0, help="Number of experts in the sparse MoE feed-forward layer. If set to 0, MoE is disabled and the standard dense FFN will be used instead.")
    
        # How many experts (top-k routing) each token is sent to during MoE feed-forward layer
        pp.add_argument("--moe-top-k", type=int, default=1, choices=[1, 2], help="How many experts (top-k routing) per token (1=Switch, 2=GShard-style).")
        
        # Coefficient for the auxiliary load-balancing loss that encourages the router to use experts evenly to prevent expert collapse
        pp.add_argument("--moe-aux-loss-coef", type=float, default=0.01, help="Coefficient for the auxiliary load-balancing loss")

    # Create the "train" subparser to handle command-line arguments for the training command
    pt = sub.add_parser("train", help="Train model from scratch")
    # Add arguments shared by both 'train' and 'generate'
    shared(pt)

    # Mini-batch size for DataLoader
    pt.add_argument("--batch-size", type=int, default=4, help="Batch size for training/evaluation")

    # Number of DataLoader worker processes used for parallel data loading
    pt.add_argument("--num-workers", type=int, default=0,help="Number of DataLoader worker processes")

    # Directory where checkpoints and logs are saved
    pt.add_argument("--save-dir", type=str, default="./checkpoints",help="Directory to save model checkpoints and logs")

    # Maximum number of training steps (batches) to run
    pt.add_argument("--max-steps", type=int, default=10_000, help="Total number of training steps")

    # Frequency (in steps) for printing training statistics
    pt.add_argument("--metric-print-freq", type=int, default=100, help="Frequency (in steps) for printing training statistics")
    
    # Frequency (in steps) for running validation and saving checkpoints
    pt.add_argument("--eval-freq", type=int, default=1000, help="Evaluation frequency (in steps)")

    # Base learning rate for the optimizer
    pt.add_argument("--lr", type=float, default=3e-4, help="Learning rate for AdamW optimizer")

    # Coefficients used for computing running averages of gradients in AdamW
    pt.add_argument("--beta1", type=float, default=0.9, help="First coefficient used for computing running averages of gradients in AdamW")
    pt.add_argument("--beta2", type=float, default=0.95, help="Second coefficient used for computing running averages of gradients in AdamW")

    # Weight decay applied by AdamW optimizer
    pt.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay coefficient applied by AdamW optimizer")

    # Maximum gradient norm for clipping to prevent exploding gradients
    pt.add_argument("--grad-clip", type=float, default=1.0, help="Maximum gradient norm for clipping")
    
    # Number of warmup steps for linear learning rate increase before cosine decay starts
    pt.add_argument("--warmup", type=int, default=1000, help="Warmup steps before cosine decay")
    
    # # Create the "generate" subparser to for text generation from a saved checkpoint 
    pg = sub.add_parser("generate", help="Generate text from a trained checkpoint")

    # Add arguments shared by both 'train' and 'generate'
    shared(pg)

    # Path to model checkpoint
    pg.add_argument("--ckpt", type=str, required=True,help="Path to model checkpoint")

    # Initial text prompts to condition the generation. Can be a single prompt (str) or a batch of prompts (List[str]).
    # The Python API accepts a list; the command line interface takes a single string. 
    pg.add_argument("--prompts", type=str, required=True, help="Prompt string for generation. Can be a single prompt (str) or a batch of prompts (List[str]). The Python API accepts a list; the command line takes a single string.")

    # Maximum number of tokens to generate
    pg.add_argument("--max-new-tokens", type=int, default=50, help="Maximum number of new tokens to generate")

    # Temperature to control randomness before converting logits to probabilities. Higher values (>1) make sampling more random; lower (<1) make it more deterministic
    pg.add_argument("--temperature", type=float, default=1.0,help="Softmax temperature for sampling. Higher values (>1) make sampling more random; lower (<1) make it more deterministic")

    # Optional parameter to restrict sampling to the top-k most probable tokens
    pg.add_argument("--top-k", type=int, default=None,help="Use top-k sampling if set")

    # Optional parameter for top-p sampling, restricts sampling to smallest set of tokens whose cumulative probability ≥ p
    pg.add_argument("--top-p", type=float, default=None, help="Use top-p sampling if set")

    # Optional end-of-sequence token id. If None, default is tokenizer.eos_token_id
    pg.add_argument("--eos-token-id", type=int, default=None, help="Override EOS token id if set")

    # Penalty factor applied to logits of previously seen tokens to reduce repetition; 1.0 disables the effect
    pg.add_argument("--repetition-penalty", type=float, default=1.15, help=" Penalty factor applied to logits of previously seen tokens to reduce repetition. 1.0 disables the effect")

    # Parse and return the command line arguments
    return p.parse_args()

def main():
    # Parse all command line parameters and the chosen subcommand into `args`
    args = parse_args()
    # Load the tokenizer
    tokenizer = build_tokenizer()
    # Build a TransformerConfig from command line interface arguments and tokenizer info 
    cfg = build_cfg_from_args(args, tokenizer)
    # Print the configurations
    print(cfg)
    # Condition to run the train code
    if args.cmd == "train":
        # Create training/validation DataLoaders with the configured lengths, batch size, workers
        train_loader, val_loader = build_dataloaders(tokenizer, max_seq_len=args.max_seq_len, batch_size=args.batch_size, num_workers=args.num_workers)
        # Start the training loop with optimizer and scheduler hyperparameters from the command line interface
        train_loop(cfg, train_loader, val_loader,
                   save_dir=args.save_dir,
                   max_steps=args.max_steps,
                   metric_print_freq=args.metric_print_freq,
                   eval_freq=args.eval_freq,
                   lr=args.lr,
                   betas=(args.beta1, args.beta2),
                   weight_decay=args.weight_decay,
                   grad_clip=args.grad_clip,
                   warmup=args.warmup )
    # Condition to run the text generation 
    elif args.cmd == "generate":
        # Choose GPU if available, otherwise fall back to CPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Initialize the model from configurations and move it to the selected device
        model = TinyGPT(cfg).to(device)
        # Load the checkpoint state dictionary onto the current device
        state = torch.load(args.ckpt, map_location=device)
        # Load weights into the model
        # strict=True: requires an exact key/shape match between model and checkpoint
        model.load_state_dict(state, strict=True)
        # Generate continuations from the given prompt using the chosen decoding settings
        text = generate_text_batch(model, tokenizer, args.prompts, args.max_new_tokens, args.temperature, args.top_k, args.top_p, eos_token_id=args.eos_token_id, repetition_penalty=args.repetition_penalty)
        # Print the generated continuations
        print(text)

# Run main() only when this file is executed as a script, what helps with multiprocessing where child
# processes re-import this file—the guard prevents main() from running twice.
if __name__ == "__main__":
    main()