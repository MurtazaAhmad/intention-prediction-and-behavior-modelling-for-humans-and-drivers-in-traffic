"""Multi-head cross-attention and positional encoding modules."""
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer-based models.
    
    In sequence models without convolution or recurrence, we must explicitly
    encode position information. This uses the standard sinusoidal encoding
    from "Attention is All You Need" (Vaswani et al., 2017).
    
    The encoding alternates between sin and cos functions with different
    frequencies, allowing the model to learn both absolute and relative positions.
    
    Args:
        d_model: Embedding dimension
        max_len: Maximum sequence length to precompute (default 200 frames ≈ 6s)
    """
    
    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        # Precompute the sinusoidal encoding for all positions up to max_len
        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]
        
        # Create position indices: [0, 1, 2, ..., max_len-1]
        position = torch.arange(0, max_len).unsqueeze(1).float()  # [max_len, 1]
        
        # Compute the frequency term: 10000^(2i/d_model)
        # This creates exponentially spaced frequencies in log space
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        
        # Apply sinusoidal encoding: even dimensions use sin, odd use cos
        pe[:, 0::2] = torch.sin(position * div_term)  # sin for even indices
        if d_model % 2 == 1:  # handle odd d_model
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer so it's not a learnable parameter
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.
        
        Args:
            x: [batch, seq_len, d_model] — input sequence embeddings
        
        Returns:
            x + pos_enc: [batch, seq_len, d_model] — sequence with positional info
        
        Note:
            Positional encoding is added (not concatenated) to preserve embedding dim.
        """
        # Extract the precomputed encoding for this sequence length and add
        return x + self.pe[:, : x.size(1)]


class CrossAttentionBlock(nn.Module):
    """
    Cross-attention layer: queries from pedestrian, keys/values from vehicle.
    
    This block allows the pedestrian representation to attend to vehicle dynamics.
    For example, high pedestrian attention to high vehicle speed might indicate
    the pedestrian is aware of approaching traffic.
    
    Architecture:
        1. Multi-head cross-attention: pedestrian queries attend to vehicle k/v
        2. Residual connection and layer norm
        3. Feed-forward network (MLP)
        4. Residual connection and layer norm
    
    Args:
        d_model: Embedding dimension
        nhead: Number of attention heads
        dim_feedforward: Intermediate dimension in feed-forward network
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        # Multi-head cross-attention: q from ped, k/v from vehicle
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        # Layer normalisation after attention
        self.norm1 = nn.LayerNorm(d_model)
        
        # Feed-forward network: expand -> relu -> contract -> dropout
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        # Layer normalisation after feed-forward
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(
        self, query: torch.Tensor, key_value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply cross-attention and feed-forward.
        
        Args:
            query: [batch, T, d_model] — pedestrian sequence
            key_value: [batch, T, d_model] — vehicle sequence
        
        Returns:
            output: [batch, T, d_model] — pedestrian representation enriched with vehicle info
            attn_weights: [batch, nhead, T, T] — attention weights for visualisation
        
        Note:
            Attention weights can be averaged across heads or visualised per head
            to understand which vehicle timesteps the pedestrian attends to.
        """
        # Cross-attention: pedestrian attends to vehicle
        attn_out, attn_weights = self.cross_attn(query, key_value, key_value)
        
        # Residual connection + normalisation
        x = self.norm1(query + attn_out)
        
        # Feed-forward with residual
        x = self.norm2(x + self.ffn(x))
        
        return x, attn_weights
