"""Abstract base class for all intention prediction models."""
import torch
import torch.nn as nn
from abc import abstractmethod, ABC


class BaseIntentionPredictor(nn.Module, ABC):
    """
    Abstract base class that all crossing intention models must inherit from.
    
    This enforces a consistent interface across all models:
    - forward() takes optional feature streams and returns logits (not probabilities)
    - Subclasses can be ablated by passing None for unwanted feature streams
    - Loss functions handle sigmoid internally, so models output raw logits
    
    Usage:
        model = SomeIntentionPredictor()  # any subclass
        logits = model(bb_seq, ego_speed_seq, context, action_seq)
        # logits shape: [batch, 1], raw logits before sigmoid
    """
    
    @abstractmethod
    def forward(
        self,
        bb_seq: torch.Tensor,
        ego_speed_seq: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        action_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Predict crossing probability from multi-modal input.
        
        Args:
            bb_seq: [batch, obs_len, 8] — bounding box sequence features
            ego_speed_seq: [batch, obs_len, 2] or None — ego vehicle speed features
            context: [batch, 7] or None — static scene context features
            action_seq: [batch, obs_len, 3] or None — pedestrian action features
        
        Returns:
            logits: [batch, 1] — raw logits (BEFORE sigmoid; loss applies sigmoid)
        
        Note:
            Models MUST handle None inputs gracefully by either:
            - Ignoring that stream (ablation)
            - Filling with zeros (for controlled comparison)
            - Raising NotImplementedError if the stream is mandatory
        """
        raise NotImplementedError
    
    def count_parameters(self) -> int:
        """Count trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
