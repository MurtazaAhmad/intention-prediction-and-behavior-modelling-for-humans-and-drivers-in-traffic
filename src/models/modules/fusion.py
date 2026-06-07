"""Feature fusion strategies for combining modalities."""
import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """
    Simplest fusion: concatenate all feature vectors along the feature dimension.
    
    This is the baseline fusion strategy. All available features are stacked
    into a single vector that is passed to the classifier head.
    
    Pros: Simple, no learnable parameters
    Cons: No interaction learning, equal weighting of all modalities
    """
    
    def forward(self, *features: torch.Tensor) -> torch.Tensor:
        """
        Concatenate feature tensors.
        
        Args:
            *features: Variable number of [batch, dim_i] tensors (or None)
        
        Returns:
            concatenated: [batch, sum(dim_i)] — all features stacked
        
        Note:
            None values are filtered out gracefully, allowing ablation.
            This enables experiments like "ped-only" or "ped + context" by passing None.
        """
        # Filter out None values to allow selective feature ablation
        valid = [f for f in features if f is not None]
        return torch.cat(valid, dim=-1)


class GatedFusion(nn.Module):
    """
    Gated fusion: learn a gate that controls contribution of each modality.
    
    This allows the model to dynamically learn how much to rely on each
    feature stream. For example, in low-visibility scenarios, the model
    might downweight the visual BB features.
    
    Architecture:
        Concatenate both streams -> MLP -> Sigmoid gate -> element-wise multiply
    
    Args:
        dim_a: Dimension of first feature stream
        dim_b: Dimension of second feature stream
    """
    
    def __init__(self, dim_a: int, dim_b: int):
        super().__init__()
        combined_dim = dim_a + dim_b
        # Gate network: learn what proportion of combined signal to keep
        self.gate = nn.Sequential(
            nn.Linear(combined_dim, combined_dim),
            nn.Sigmoid(),  # Output in [0, 1]
        )
    
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Fuse two feature streams with learned gating.
        
        Args:
            a: [batch, dim_a] — first feature stream
            b: [batch, dim_b] — second feature stream
        
        Returns:
            gated: [batch, dim_a + dim_b] — concatenated streams with gated weighting
        
        Note:
            Gate value 1.0 keeps signal unchanged; 0.0 suppresses it.
            This soft gating allows gradient flow during training.
        """
        # Concatenate both streams
        combined = torch.cat([a, b], dim=-1)
        # Learn how much of each modality to use
        gate = self.gate(combined)
        # Apply gate (element-wise multiplication)
        return combined * gate
