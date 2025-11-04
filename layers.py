import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import TYPE_CHECKING

# Import is only active for type checkers, not at runtime to avoid cyclic imports
if TYPE_CHECKING:
    from .model import TransformerConfig

class LayerNorm(nn.Module):
    """
     Implementation of Layer Normalization:
     - Normalizes the input across the last dimension (features)
     - Then applies a learnable scale (weight) and shift (bias)
    """
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        #Constant to prevent division by zero in sqrt(var + eps)
        self.eps = eps
        # Initialize learnable scale parameter (weight) with hidden_size shape
        # Initialized so that normalization still occurs, but the affine transform starts as identity, so scaling/shifting does not alter the output initially
        self.weight = nn.Parameter(torch.ones(hidden_size))
        # Initialize learnable shift parameter (bias) with hidden_size shape
        # Initialized so that normalization still occurs, but the affine transform starts as identity, so scaling/shifting does not alter the output initially
        self.bias = nn.Parameter(torch.zeros(hidden_size))
    
    # Forward pass;
    # x: input tensor with shape (B, S, H), where B = batch size, S = sequence length, H = hidden size (features)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute mean across the feature dimension for each token. Output shape: (B, S, 1) with keepdim broadcasting
        mean = x.mean(dim=-1, keepdim=True)

        # Compute variance across the feature dimension (H) for each token. Output shape: (B, S, 1) with keepdim broadcasting
        # unbiased=False: divide by N instead of N-1
        var  = x.var(dim=-1, unbiased=False, keepdim=True)

        # Apply input's normalization. Output shape: (B, S, H)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        # Apply learnable affine transformation. Output shape: (B, S, H)
        return self.weight * x_norm + self.bias
    
class RMSNorm(nn.Module):
    """
    Implementation of RMS Normalization:
    - Normalizes the input across the last dimension (features) using Root Mean Square (RMS)
    - Then applies a learnable scale (weight) without shift (bias) by default.
    """
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        #Constant to prevent division by zero in sqrt(RMS^2 + eps)
        self.eps = eps
        # Initialize learnable scale parameter (weight) with hidden_size shape
        # Initialized so that normalization still occurs, but the affine transform starts as identity, so scaling/shifting does not alter the output initially
        self.weight = nn.Parameter(torch.ones(hidden_size))

    # Forward pass;
    # x: input tensor with shape (B, S, H), where B = batch size, S = sequence length, H = hidden size (features)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS across the last dimension (H) for each token. Output shape: (B, S, 1) with keepdim broadcasting
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Normalize by RMS. Output shape: (B, S, H)
        x_norm = x / rms
        # Apply learnable affine transformation. Output shape: (B, S, H)
        return self.weight * x_norm
    
class SinusoidalPositionalEncoding(nn.Module):
    """
    Implementation of Sinusoidal Positional Encoding:
    - Creates fixed sinusoidal encodings for each position in the sequence
    - Uses sine for even dimensions and cosine for odd dimensions
    - Added to token embeddings to inject information about word order
    """

    def __init__(self, hid_dim: int, max_seq_len: int):
       super().__init__()
       # Initialize positional encoding matrix with shape (max_seq_len, hid_dim)
       pos_enc = torch.zeros(max_seq_len, hid_dim)
       # Build a vector of positions: [[0], [1], [2], ..., [max_seq_len-1]] (output shape: (max_seq_len, 1))
       # unsqueeze(1): adds the extra dimension to make broadcasting easier later
       position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
       # Create frequency scaling factors for sine/cosine. Output shape: (hid_dim/2, )
       div_term = torch.exp(torch.arange(0, hid_dim, 2).float() * (-math.log(10000.0) / hid_dim))
       # Fill the even dimensions (0, 2, 4, ...) with sine
       pos_enc[:, 0::2] = torch.sin(position * div_term)
       # Fill the odd dimensions (1, 3, 5, ...) with cosine and same frequencies as the sine values, but with a 90° phase shift
       pos_enc[:, 1::2] = torch.cos(position * div_term[: pos_enc[:, 1::2].shape[1]])
       # Store the positional encoding as a non-trainable buffer so it is not updated by the optimizer
       # persistent=False: avoids writing it into state_dict checkpoints so it could be always recomputed
       self.register_buffer("pos_enc", pos_enc, persistent=False)

    # Forward pass;
    # x: input tensor with shape (B, S, H), where B = batch size, S = sequence length, H = hidden size (features)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract the actual sequence length (S) from the input tensor
        S = x.size(1)
        # Add the precomputed positional encodings to the input embeddings
        # self.pos_enc[:S, :]: takes only the first S rows to match current sequence length
        return x + self.pos_enc[:S, :]
    
class FFN(nn.Module):
    """
    Feed-Forward Network (FFN) used inside Transformer blocks:
    - Can serve as the standard dense FFN or as an MoE expert (same structure).
    - Supports two activation variants: ReLU and SwiGLU.
    - Applies dropout for regularization.
    - Expands the hidden dimension from hid_dim to feed_forw_dim, applies non-linearity/gating, 
      then projects back down to hid_dim.
    """

    # Initialize the module with the given Transformer configuration
    # cfg (TransformerConfig): configuration object holding model hyperparameters
    def __init__(self, cfg: "TransformerConfig"):
        super().__init__()
        # Save the entire configuration object for later reference
        self.cfg = cfg
        # Initialize Dropout for regularization
        self.dropout = nn.Dropout(cfg.dropout)

        # Case 1: Transformer Feed-Forward block with ReLU
        if cfg.activation == "relu":
            # Linear layer to project from hid_dim to feed_forw_dim
            self.fc1 = nn.Linear(cfg.hid_dim, cfg.feed_forw_dim)
            # Linear layer to project back from feed_forw_dim to hid_dim
            self.fc2 = nn.Linear(cfg.feed_forw_dim, cfg.hid_dim)
            # Initialize ReLU activation function for non-linearity
            self.act = nn.ReLU()

        # Case 2: Transformer Feed-Forward block with SwiGLU
        elif cfg.activation == "swiglu":
            # Linear layer to first projection branch from hid_dim to feed_forw_dim
            self.w = nn.Linear(cfg.hid_dim, cfg.feed_forw_dim)
            # Linear layer to second projection branch from hid_dim to feed_forw_dim
            self.v = nn.Linear(cfg.hid_dim, cfg.feed_forw_dim)
            # Linear layer to project back from feed_forw_dim to hid_dim
            self.out = nn.Linear(cfg.feed_forw_dim, cfg.hid_dim)

        # Raise error if an unsupported activation type according Literal in config is provided
        else:
            raise ValueError(f"Unknown activation {cfg.activation}")
    
    # Forward pass:
    # x: input tensor with shape (B, S, H), where B = batch size, S = sequence length, H = hidden size (features)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Forward pass for ReLU feed-forward network
        if self.cfg.activation == "relu":
            # fc1(x): expand hidden size from hid_dim to feed_forw_dim (step 1)
            # .act(...): apply ReLU activation (step 2)
            # .dropout(...): apply dropout to hidden activations (step 3)
            # .fc2(...): project back to original size from feed_forw_dim to hid_dim (step 4)
            x = self.fc2(self.dropout(self.act(self.fc1(x))))
            # Dropout on final projection
            x = self.dropout(x)
            return x

        # Forward pass for SwiGLU feed-forward network
        else:
            # First linear projection branch from hid_dim to feed_forw_dim
            a = self.w(x)
            # Second linear projection branch from hid_dim to feed_forw_dim with SiLU activation
            b = F.silu(self.v(x))
            # a * b: elementwise gated multiplication
            # .dropout(...): apply dropout to hidden activations
            # .out(...): project back to original size from feed_forw_dim to hid_dim
            x = self.out(self.dropout(a * b))
            # Dropout on final projection
            x = self.dropout(x)
            return x

class MoE(nn.Module):
    """
    Mixture-of-Experts (MoE) feed-forward module:
    - Uses a learned router (gate) to select top-k experts per token
    - Each expert is a standard FFN with shared configurations
    - Computes a load-balancing auxiliary loss to encourage even routing
    - Merges expert outputs via probability-weighted sum
    """

    # Initialize the module with the given Transformer configuration
    # cfg (TransformerConfig): configuration object holding model hyperparameters
    def __init__(self, cfg: "TransformerConfig"):
        super().__init__()
        # Ensure that MoE is configured with at least one expert
        assert cfg.moe_num_experts > 0
        # Save the entire configuration object for later reference
        self.cfg = cfg
        # Number of experts in the sparse MoE feed-forward layer
        self.exp = cfg.moe_num_experts
        # How many experts (top-k routing) each token is sent to during MoE feed-forward layer
        self.k = cfg.moe_top_k
        # Hidden size of tokens (feature dimension)
        self.hid_dim = cfg.hid_dim

        # Router linear layer to match token features to logits over experts
        self.gate = nn.Linear(self.hid_dim, self.exp, bias=True)
        
        # Instantiate 'exp' experts. Each one is implemented as FFN with the same configuration
        self.experts = nn.ModuleList([FFN(cfg) for _ in range(self.exp)])

    # Forward pass:
    # x: input tensor with shape (B, S, H), where B = batch size, S = sequence length, H = hidden size (features)
    def forward(self, x: torch.Tensor):
    
        # Extract the actual batch size (B), sequence length (S) and hidden size (H) from the input tensor
        B, S, H = x.shape
        # Flatten tokens to (T, H) for routing, where T is total tokens 
        T = B * S
        x_flat = x.view(T, H)
        
        # Compute router logits for each token across 'exp' experts. Output shape (T, exp)
        gate_logits = self.gate(x_flat)
        # Convert logits to probabilities over experts per token. Output shape (T, exp)
        gate_probs  = F.softmax(gate_logits, dim=-1)
        # Select top-k experts per token:
        # gate_probs: probabilities over experts per token
        # self.k: number of experts
        # topk_vals: per-token probabilities for the selected experts. Output shape (T, k)
        # topk_idx : per-token expert indices. Output shape (T, k)
        topk_vals, topk_idx = torch.topk(gate_probs, self.k, dim=-1)
        
        # importance: sum of routing probabilities with respect to each expert across all tokens. Output shape is (E,)
        importance = gate_probs.sum(dim=0)
        # Initialize number of times each expert was actually selected among the top-k across all tokens (initial with zero values)
        # dtype=importance.dtype: ensures correct dtype with respect to input importance
        # device=x.device: ensures correct device with respect to input x
        load = torch.zeros(self.exp, device=x.device, dtype=importance.dtype)
        # Count how many times each expert was actually selected at the i-th top-k position
        for i in range(self.k):
            load += torch.bincount(topk_idx[:, i], minlength=self.exp).to(load.dtype)
        # Normalize importance and load to probability distributions
        # .clamp_min(1e-9): ensures the denominator is never smaller than 1e-9.
        importance = importance / importance.sum().clamp_min(1e-9)
        load = load / load.sum().clamp_min(1e-9)
        # Compute auxiliary loss that encourages balanced expert usage to prevent expert collapse by promoting uniform routing across experts
        aux_loss = (self.exp * (importance * load).sum())

        # Initialize output buffer (T, H) with zeros. It has same dtype and device as x_flat
        y_flat = torch.zeros_like(x_flat)

        for i in range(self.k):
            # Expert indices chosen at top-k position i. Output shape is (T,)
            idx_i = topk_idx[:, i]
            # Corresponding router probabilities for those choices. Output shape is (T,)
            w_i   = topk_vals[:, i]
            
            # Process tokens expert-by-expert
            for e in range(self.exp):
                # Boolean mask for tokens routed to expert e at this top-k slot
                sel = (idx_i == e)
                # Skip work if no tokens were routed to expert e in this slot
                if sel.any().item():
                    # Subset of token embeddings destined for expert e at this slot. Output shape (Te, H)
                    x_e = x_flat[sel]
                    # Run expert e feed forward network on its assigned tokens. Output shape (Te, H)
                    y_e = self.experts[e](x_e)
                    # Multiply expert outputs by routing probability and add to merged buffer
                    # w_i[sel]: unsqueeze primari w_i shape from (Te,) into (Te, 1) to broadcast over H
                    y_flat[sel] += (w_i[sel].unsqueeze(1) * y_e)
        
        # Reshape back to (B, S, H)
        y = y_flat.view(B, S, H)
        # Return merged outputs and the auxiliary load-balancing loss
        return y, aux_loss
    
def make_norm(cfg: "TransformerConfig") -> nn.Module:
    """
    Function to create a normalization layer based on the model configuration.

    Args:
        cfg (TransformerConfig): configuration object holding model hyperparameters

    Returns:
        Either a custom LayerNorm or RMSNorm layer
    """
    # Case 1: Use custom LayerNorm to normalize across the last dimension
    if cfg.norm_type == "layernorm":
        return LayerNorm(cfg.hid_dim)
    # Case 2: Use custom RMSNorm to normalize by root mean square of activations
    elif cfg.norm_type == "rmsnorm":
        return RMSNorm(cfg.hid_dim)
    # Raise error if an unsupported normalization layer according Literal in config is provided
    else:
        raise ValueError(f"Unknown norm_type {cfg.norm_type}")