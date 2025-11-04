from typing import Optional, Literal, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import MultiHeadSelfAttention
from .layers import make_norm, FFN, MoE, SinusoidalPositionalEncoding

# Define a type alias for the normalization method to avoid accidentally pass an invalid normalization type
NormType = Literal["layernorm", "rmsnorm"]
# Define a type alias for LayerNorm placement mode
# "pre": apply LayerNorm before the residual addition
# "post": apply LayerNorm after the residual addition
LayNorm = Literal["pre", "post"]
# Activation function must be either ReLU or SwiGLU
ActivationType = Literal["relu", "swiglu"]

class TransformerConfig:
    def __init__(
        self,
        
        # Number of unique tokens in the vocabulary
        vocab_size: int,

        # Maximum sequence length of tokens per example after padding/truncation that the model can process
        max_seq_len: int,

        # Hidden dimension size for embeddings, attention and FFN
        hid_dim: int = 384,

        # Number of attention heads in multi-head self-attention
        num_heads: int = 6,

        # Number of stacked Transformer decoder blocks
        num_layers: int = 6,

        # Feed-forward layer hidden size
        feed_forw_dim: Optional[int] = None,

        # Dropout rate applied to embeddings, attention and FFN
        dropout: float = 0.1,

        # Type of normalization to use ("layernorm" by default or "rmsnorm")
        norm_type: NormType = "layernorm",

        # Placement of normalization relative to sublayers:
        # 'pre': normalize inputs before attention/FFN (pre-norm). It is used by default
        # 'post': normalize outputs after residual addition (post-norm)
        lay_norm: LayNorm = "pre",

        # Activation function in the FFN ("relu" by default or "swiglu")
        activation: ActivationType = "relu",

        # Whether to use residual around attention 
        # True: gets output = input + attention output
        # False: gets output = attention output)
        use_atten_resid: bool = True,

        # Token ID used for padding ignored in loss computation
        pad_id: Optional[int] = None,

        # Number of key/value heads for Grouped Query Attention (GQA). If None, it defaults to num_heads and behaves like standard MHA
        num_kv_heads: Optional[int] = None,

        # Number of experts in the sparse MoE feed-forward layer.
        # If set to 0, MoE is disabled and the standard dense FFN will be used instead
        moe_num_experts: int = 0,

        # How many experts (top-k routing) each token is sent to during MoE feed-forward layer.
        moe_top_k: int = 1,
        
        # Coefficient for the auxiliary load-balancing loss that encourages the router to use experts evenly to prevent expert collapse.
        moe_aux_loss_coef: float = 0.01
    ):
            
            self.vocab_size = vocab_size
            self.max_seq_len = max_seq_len
            self.hid_dim = hid_dim
            self.num_heads = num_heads
            self.num_layers = num_layers
            self.feed_forw_dim = feed_forw_dim
            self.dropout = dropout
            self.norm_type = norm_type
            self.lay_norm = lay_norm
            self.activation = activation
            self.use_atten_resid = use_atten_resid
            self.pad_id = pad_id
            self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
            self.moe_num_experts = moe_num_experts
            self.moe_top_k = moe_top_k
            self.moe_aux_loss_coef = moe_aux_loss_coef

            
            # Set feed-forward layer hidden size to the default 4 * hid_dim, if this values was not provided during parameter initiaalization
            if self.feed_forw_dim is None:
                self.feed_forw_dim = 4 * self.hid_dim

            # If MoE is enabled (when moe_num_experts > 0), enforce valid routing configuration:
            # - top-k must be either 1 (Switch) or 2 (GShard), which are the standard, efficient routing choices
            # - top-k can not exceed the total number of experts
            if self.moe_num_experts > 0:
                assert self.moe_top_k in (1, 2), "MoE top-k must be 1 or 2"
                assert self.moe_top_k <= self.moe_num_experts, "The top-k value can not exceed the total number of experts"
    
            # Check to ensure that the hidden dimension can be evenly split across all attention heads to avoid 
            assert self.hid_dim % self.num_heads == 0, "Hidden dimension must be divisible by number of attention heads"
            # Check to ensure that the number of attention heads can be evenly split across all KV heads for GQA
            assert self.num_heads % self.num_kv_heads == 0, "Number of attention heads must be divisible of number of KV heads for GQA"
    
    # Function to print the defined configurations
    def __repr__(self):
        return (
            "TransformerConfig("
            f"vocab_size={self.vocab_size}, "
            f"max_seq_len={self.max_seq_len}, hid_dim={self.hid_dim}, "
            f"num_heads={self.num_heads}, num_layers={self.num_layers}, "
            f"feed_forw_dim={self.feed_forw_dim}, dropout={self.dropout}, "
            f"norm_type='{self.norm_type}', lay_norm='{self.lay_norm}', "
            f"activation='{self.activation}', use_atten_resid={self.use_atten_resid}, "
            f"pad_id={self.pad_id}, num_kv_heads={self.num_kv_heads}, "
            f"moe_num_experts={self.moe_num_experts}, moe_top_k={self.moe_top_k}, "
            f"moe_aux_loss_coef={self.moe_aux_loss_coef}"
            ")"
        )

class DecoderBlock(nn.Module):
    """
    Implementation of a single Transformer Decoder Block:
    - Applies multi-head self-attention followed by an feed-forward network
    - Includes two normalization layers (either LayerNorm or RMSNorm based on config)
    - Supports two normalization modes (either "pre-norm" (normalize before sublayer) or "post-norm" (normalize after sublayer based on config)
    - Optionally applies residual connections around the attention block
    """
    
    # Initialize the module with the given Transformer configuration
    # cfg (TransformerConfig): configuration object holding model hyperparameters
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        # Save the entire configuration object for later reference
        self.cfg = cfg
        # Initialize multi-head self-attention sublayer
        self.attn = MultiHeadSelfAttention(cfg)
        # Initialize normalization layer for the attention sublayer
        self.norm1 = make_norm(cfg)
        # Initialize normalization layer for the FFN sublayer
        self.norm2 = make_norm(cfg)
         
        # Boolean attribute to define whether to use a Mixture-of-Experts (MoE) or a standard feed-forward network (FFN)
        # If number of experts greater then 0, MoE will be used, otherwise fall back to the standard FFN
        self.use_moe = (cfg.moe_num_experts > 0)    
        if self.use_moe:
            # Initialize a Mixture-of-Experts feed-forward sublayer
            self.feed_forw = MoE(cfg)
        else:
            # Initialize a standard feed-forward sublayer
            self.feed_forw = FFN(cfg)

    # Forward pass;
    # x: input tensor with shape (B, S, H), where B = batch size, S = sequence length, H = hidden size (features)
    # attn_mask: masks out padding positions (is optional)
    def forward(self,x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        # Initialize auxiliary loss accumulator for actual block
        # For MoE blocks, this will later store the load-balancing loss from expert routing
        # For non-MoE blocks, it stays as a zero scalar
        # x.new_zeros(()) ensures correct device and dtype with respect to input x
        aux = x.new_zeros(())

        # Case 1: Pre-Norm mode (apply normalization before each sublayer)
        if self.cfg.lay_norm == "pre":         
            # Normalize input before attention
            x_norm = self.norm1(x)
            # Apply multi-head self-attention
            attn_out = self.attn(x_norm, attn_mask)
            # Residual connection around attention 
            # If use_atten_resid = True: output = input + attention output
            # If use_atten_resid = False: output = attention output 
            if self.cfg.use_atten_resid:
                x = x + attn_out
            else:
                x = attn_out
            
            # Normalize multi-head self-attention output before passing into FFN
            x_norm = self.norm2(x)
            
            # Apply the feed-forward stage
            if self.use_moe:
                # If MoE is enabled:
                # - feed_forw_out: transformed hidden states with output shape (B, S, H)
                # - aux: scalar auxiliary loss computed inside the MoE 
                feed_forw_out, aux = self.feed_forw(x_norm)
            else:
                # If MoE is not used, just apply the standard feed-forward network without auxiliary loss computation, so aux stays zero
                feed_forw_out = self.feed_forw(x_norm)
            # Add residual connection around FFN to avoid vanishing/exploding gradient problems
            x = x + feed_forw_out
            return x, aux

        else:
            # Apply multi-head self-attention
            attn_out = self.attn(x, attn_mask)
            # Residual connection around attention 
            # If use_atten_resid = True: output = input + attention output
            # If use_atten_resid = False: output = attention output 
            if self.cfg.use_atten_resid:
                x = x + attn_out
            else:
                x = attn_out
            # Normalize multi-head self-attention output before passing into FFN
            x_norm = self.norm1(x)
            
            # Apply the feed-forward stage
            if self.use_moe:
                # If MoE is enabled:
                # - feed_forw_out: transformed hidden states with output shape (B, S, H)
                # - aux: scalar auxiliary loss computed inside the MoE 
                feed_forw_out, aux = self.feed_forw(x_norm)
            else:
                # If MoE is not used, just apply the standard feed-forward network without auxiliary loss computation, so aux stays zero
                feed_forw_out = self.feed_forw(x_norm)
            # Add residual connection around FFN to avoid vanishing/exploding gradient problems
            x = x + feed_forw_out
            # Normalize FFN output
            x = self.norm2(x)
            return x, aux
        
class DecoderTransformer(nn.Module):
    """
    Decoder Transformer language model with optional Mixture-of-Experts (MoE) blocks:
    - Converts input token ids into dense embeddings and adds sinusoidal positional encodings
    - Applies dropout to embeddings for regularization
    - Passes the sequence through a stack of Transformer decoder blocks. Each block contains self-attention, FFN, normalization, and residual connections
    - Accumulates auxiliary MoE losses across blocks for use in training. If no MoE is used, it is zero
    - Optionally applies a final normalization step if pre-norm mode is used
    - Projects the hidden states to vocabulary logits for language modeling
    """
    
    # Initialize the module with the given Transformer configuration
    # cfg (TransformerConfig): configuration object holding model hyperparameters
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        # Save the entire configuration object for later reference
        self.cfg = cfg

        # Initialize embedding layer to project vocab indices into hidden vectors
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hid_dim)
        # Initialize positional encoding to inject position information into token embeddings
        self.pos_enc = SinusoidalPositionalEncoding(cfg.hid_dim, cfg.max_seq_len)
        # Initialize dropout layer applied to embeddings
        self.drop = nn.Dropout(cfg.dropout)

        # Define a stack of Transformer decoder blocks.
        # nn.ModuleList([...]): registers each DecoderBlock as part of the model,
        # ensuring that all of their learnable parameters (like attention weights,
        # FFN weights, and LayerNorm scale/bias) are included in model.parameters()
        # and are updated during training within each block.
        # cfg.num_layers: determines the total number of blocks in the Transformer.
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.num_layers)])

        # Final normalization layer:
        # If pre-norm mode: apply a normalization at the very end of the Transformer (needed because outputs would otherwise remain unnormalized).
        # If post-norm mode: no extra normalization (it was already done in last decoder block), so use nn.Identity() which simply returns the input unchanged.
        self.norm_final = make_norm(cfg) if cfg.lay_norm == "pre" else nn.Identity()

        # Output projection layer to transform each hidden state vector of size hid_dim into a vector of vocabulary size to produce the logits 
        # over the vocabulary for each token position.
        self.vocab_size_vec = nn.Linear(cfg.hid_dim, cfg.vocab_size, bias=False)

        # Apply weight initialization to all submodules of the model (like Linear, Embedding etc.) using the implemented _init_weights function
        self.apply(self._init_weights)

        # Reuse the same weight matrix for the token embedding layer and the output
        # projection layer (vocab_size_vec) to improve language modeling performance by enforcing that
        # input and output embeddings share the same semantic space.
        self.vocab_size_vec.weight = self.tok_emb.weight

    def _init_weights(self, module):
        # Check if the given module is Linear layer
        if isinstance(module, nn.Linear):
            # Initialize Linear layer weights using Xavier uniform initialization
            nn.init.xavier_uniform_(module.weight)
            # If the Linear layer has a bias term, initialize it with zeros
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        # Check if the given module is an Embedding layer
        elif isinstance(module, nn.Embedding):
            # Initialize embedding weights with a normal distribution (mean=0, std=0.02)
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # Forward pass;
    # input_ids: token indices of shape (B, S), where B = batch size, S = sequence length
    # attention_mask: optional mask to ignore <PAD> tokens in the input;
    # causal (look-ahead) mask is always applied internally by the attention mechanism
    # Return: logits of shape (B, S, vocab_size)
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Extract batch size (B) and sequence length (S) from input_ids of shape (B, S)
        B, S = input_ids.shape
        # Check to ensure that current sequence length does not exceed the configured maximum
        assert S <= self.cfg.max_seq_len, "Sequence length exceeds model max_seq_len"
        
        # Map token ids to dense vectors (token embeddings)
        # Output shape: (B, S, H)
        x = self.tok_emb(input_ids)
        # Add sinusoidal positional encodings to inject order information 
        # Output shape remains (B, S, H)
        x = self.pos_enc(x)
        # Apply dropout to embeddings + positions for regularization
        # Output shape remains (B, S, H)
        x = self.drop(x)
       
        # Initialize accumulator for auxiliary loss terms from Mixture-of-Experts (MoE) layers
        # x.new_zeros(()): creates a scalar zero tensor on the same device and dtype as x to ensure no device mismatch when summing with future auxiliary values
        total_aux = x.new_zeros(())

        # Pass through each Transformer decoder block in the stack, where each block returns:
        #  - x: transformed hidden states with output shape (B, S, H)
        #  - aux: scalar auxiliary loss from each block. It is zero, if no MoE is used
        # total_aux: accumulates all auxiliary loss values into a single scalar 
        for block in self.blocks:
            x, aux = block(x, attn_mask=attention_mask)
            total_aux = total_aux + aux

        # Apply final normalization
        # Output shape (B, S, H)
        x = self.norm_final(x)
        
        # Project hidden states to logits for each token position over the vocabulary
        # Output shape (B, S, vocab_size)
        logits = self.vocab_size_vec(x)
       
        # Store the total auxiliary loss in the model instance to make it accessible outside the forward pass
        self.last_moe_aux_loss = total_aux
        return logits
    
class TinyGPT(nn.Module):
    """
    Wrapper around a decoder Transformer:
    - Holds a configured Decoder model (DecoderTransformer)
    - Forwards inputs to obtain logits over the vocabulary
    - Computes token-level cross-entropy loss, ignoring padding tokens via cfg.pad_id
    """

    # Initialize the module with the given Transformer configuration
    # cfg (TransformerConfig): configuration object holding model hyperparameters
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        # Save the entire configuration object for later reference
        self.cfg = cfg
        # Define Decoder Transformer, which is initialized from cfg, as main language model
        self.model = DecoderTransformer(cfg)
    
    # Forward pass;
    # batch: dictionary with training inputs:
    #   - batch["input_ids"]: tensor of shape (B, S) with token ids
    #   - batch["labels"]: tensor of shape (B, S) with target token ids
    #   - batch["attention_mask"]: mask of shape (B, S) to ignore <PAD> tokens (is optional)
    # Return: dictionary with
    #   - loss: scalar cross-entropy loss
    #   - logits: prediction scores over the vocabulary with shape (B, S, vocab_size)
    def forward(self, batch: dict) -> dict:
        # Extract token ids (inputs)
        input_ids = batch["input_ids"]
        # Extract padding mask if it was provided, otherwise None
        attn_mask = batch.get("attention_mask", None)
        # Extract training targets (labels) if they were provided, otherwise None
        labels = batch.get("labels", None)
        # If labels were provided, ensure they are in integer type for cross-entropy loss calculation
        if labels is not None:
            labels = labels.long()
    
        # Run the decoder model to obtain logits over the vocabulary
        # Output shape: (B, S, vocab_size)
        logits = self.model(input_ids, attention_mask=attn_mask)

        # Retrieve the auxiliary loss that was stored during the forward pass of the DecoderTransformer
        # If no MoE layers were used, auxiliary loss will be 0 
        aux = self.model.last_moe_aux_loss

         # Initialize output dictionary
        out = {"logits": logits, "aux_loss": aux}
    
        if labels is not None:
            # Compute cross-entropy loss:
            # logits.reshape(-1, logits.size(-1)): reshape logits from (B, S, V) into (B*S, V) shape so each token position is treated 
            # as a separate sample, which is expected shape for cross-entropy
            # labels.reshape(-1): reshape labels from (B, S) into (B*S,) shape so each label aligns with the corresponding row in flattened logits
            # ignore_index: tells cross-entropy to skip tokens with this index to exclude them from both loss computation and gradient updates
            cr_entr = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=self.cfg.pad_id if self.cfg.pad_id is not None else -100,
            )
            # Compute the total loss:
            # - cr_entr: main cross-entropy loss
            # - aux: auxiliary load-balancing loss from MoE layers
            # - moe_aux_loss_coef: coefficient for the auxiliary load-balancing loss that encourages the router to use experts evenly to prevent expert collapse
            loss = cr_entr + self.cfg.moe_aux_loss_coef * out["aux_loss"]
            # Add losses to output dictionary
            out["loss"] = loss
            out["cross_entropy_loss"] = cr_entr
        return out