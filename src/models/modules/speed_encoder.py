"""Ego-vehicle speed sequence encoder using LSTM."""
import torch
import torch.nn as nn


class SpeedEncoder(nn.Module):
    """
    Encodes ego-vehicle speed sequences using LSTM.
    
    The speed stream contains vehicle dynamics:
    - Normalised speed (in [0,1])
    - Acceleration (first-order difference of speed)
    
    This encoder learns temporal patterns in vehicle motion relative to
    the pedestrian. High speed may indicate danger; acceleration/deceleration
    may signal intent to cross or avoid.
    
    Architecture: Identical to BBEncoder but with different dimensions.
    
    Args:
        input_dim: Number of input features per frame (default 2: speed, acceleration)
        embed_dim: Embedding dimension
        hidden_dim: LSTM hidden state dimension
        num_layers: Number of LSTM layers
        dropout: Dropout between LSTM layers
    """
    
    def __init__(
        self,
        input_dim: int = 2,
        embed_dim: int = 16,
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        # Embed input features
        self.embedding = nn.Linear(input_dim, embed_dim)
        # LSTM to capture temporal patterns in vehicle motion
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hidden_dim = hidden_dim
    
    def forward(self, ego_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Process ego-vehicle speed sequence.
        
        Args:
            ego_seq: [batch, obs_len, 2] — speed features (speed, acceleration) per frame
        
        Returns:
            output: [batch, obs_len, hidden_dim] — LSTM hidden states at each timestep
            h_n: [batch, hidden_dim] — final hidden state
        
        Note:
            Similar structure to BBEncoder but operating on lower-dimensional input.
            This allows independent learning of vehicle dynamics vs pedestrian motion.
        """
        # Embed and process through LSTM
        x = self.embedding(ego_seq)  # [B, T, embed_dim]
        output, (h_n, _) = self.lstm(x)  # [B, T, hidden], [num_layers, B, hidden]
        h_n = h_n.squeeze(0)  # [B, hidden_dim]
        
        return output, h_n
