"""Scene context encoder (static features)."""
import torch
import torch.nn as nn


class ContextEncoder(nn.Module):
    """
    Encodes static scene context through a shallow MLP.
    
    The context stream contains scene-level information:
    - Crosswalk presence
    - Traffic light state (one-hot: none, red, green)
    - Intersection presence
    - Number of lanes (normalised)
    - Time of day (night flag)
    
    Unlike BB and speed which are temporal sequences, context is static per clip.
    A simple MLP is sufficient to produce a context embedding.
    
    Architecture:
        MLP: input_dim -> hidden_dim -> ReLU -> output_dim -> ReLU
    
    Args:
        input_dim: Number of context features (default 7)
        hidden_dim: Intermediate layer dimension
        output_dim: Output embedding dimension
    """
    
    def __init__(self, input_dim: int = 7, hidden_dim: int = 16, output_dim: int = 16):
        super().__init__()
        # Two-layer MLP with ReLU activations for non-linearity
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )
        self.output_dim = output_dim
    
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Encode static context features.
        
        Args:
            context: [batch, 7] — scene context features (static per clip)
        
        Returns:
            embeddings: [batch, output_dim] — context embedding
        
        Note:
            Context is per-clip (not per-frame), so there's no temporal dimension.
            The embedding is typically broadcast across all timesteps or
            concatenated with temporal encodings before classification.
        """
        return self.mlp(context)
