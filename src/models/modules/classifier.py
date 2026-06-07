"""Final classification head for crossing intention."""
import torch
import torch.nn as nn


class IntentionClassifier(nn.Module):
    """
    Final MLP classification head: fused features → crossing probability logit.
    
    This module takes concatenated (fused) feature vectors from all modalities
    and produces a single binary prediction (crossing: 1 or not crossing: 0).
    
    Architecture:
        input_dim -> hidden_dim -> ReLU -> Dropout
        -> hidden_dim//2 -> ReLU -> Dropout
        -> 1 (logit, no activation)
    
    Note:
        The output is RAW LOGITS (no sigmoid). The loss function applies
        sigmoid internally (e.g., BCEWithLogitsLoss).
    
    Args:
        input_dim: Size of fused feature vector (e.g., 128 after concatenation)
        hidden_dim: First hidden layer dimension
        dropout: Dropout probability for regularisation
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        # MLP: gradually reduce feature dimension and apply regularisation
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),  # Output logit (no activation)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify fused features.
        
        Args:
            x: [batch, input_dim] — fused feature vector (concatenation of all streams)
        
        Returns:
            logits: [batch, 1] — raw logits (apply sigmoid outside for probabilities)
        
        Note:
            Output shape is [batch, 1] to match the loss function expectations.
            Loss functions like BCEWithLogitsLoss expect [batch, 1] targets and outputs.
        """
        return self.mlp(x)
