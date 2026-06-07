"""Bounding box sequence encoder using LSTM."""
import torch
import torch.nn as nn


class BBEncoder(nn.Module):
    """
    Encodes pedestrian bounding box sequences using LSTM.
    
    The bounding box stream contains spatiotemporal information:
    - Center coordinates and size (normalized to [0,1])
    - First-order differences (velocity-like signals)
    
    This encoder learns temporal patterns in pedestrian motion.
    
    Architecture:
        Linear embedding: input_dim -> embed_dim
        LSTM: embed_dim -> hidden_dim (with dropout if num_layers > 1)
    
    Args:
        input_dim: Number of input features per frame (default 8: cx, cy, w, h, dx, dy, dw, dh)
        embed_dim: Embedding dimension after first linear layer
        hidden_dim: LSTM hidden state dimension
        num_layers: Number of LSTM layers (default 1)
        dropout: Dropout probability applied between LSTM layers if num_layers > 1
    """
    
    def __init__(
        self,
        input_dim: int = 8,
        embed_dim: int = 32,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        # Project input features to embedding space for better representability
        self.embedding = nn.Linear(input_dim, embed_dim)
        # LSTM processes temporal sequence with optional dropout regularisation
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hidden_dim = hidden_dim
    
    def forward(self, bb_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Process bounding box sequence.
        
        Args:
            bb_seq: [batch, obs_len, 8] — bounding box features for each frame
        
        Returns:
            output: [batch, obs_len, hidden_dim] — LSTM hidden states at each timestep
            h_n: [batch, hidden_dim] — final hidden state (most recent frame)
        
        Note:
            h_n is extracted from the last layer and squeezed to [batch, hidden_dim].
            This is typically used as the summarised representation of the sequence.
        """
        # Embed input to higher-dimensional space
        x = self.embedding(bb_seq)  # [B, T, embed_dim]
        
        # Pass through LSTM to get all hidden states and final cell state
        output, (h_n, _) = self.lstm(x)  # [B, T, hidden], [num_layers, B, hidden]
        
        # Extract final hidden state from the top LSTM layer and squeeze
        h_n = h_n.squeeze(0)  # [B, hidden_dim]
        
        return output, h_n
