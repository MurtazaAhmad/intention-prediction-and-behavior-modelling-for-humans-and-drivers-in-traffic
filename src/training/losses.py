"""Loss functions for crossing intention prediction."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance in binary classification.
    
    The pedestrian crossing task is typically imbalanced: most pedestrians
    do NOT cross, so a model trained with standard BCE would become lazy
    and predict "no crossing" for everything.
    
    Focal loss downweights easy negatives and focuses on hard positives:
        FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    where p_t is the model's predicted probability for the true class.
    
    Parameters:
        alpha: Weighting factor for the loss (default 0.75)
               Higher alpha gives more weight to positive class (crossing)
        gamma: Focusing parameter (default 2.0)
               Higher gamma focuses more on hard examples
               gamma=0 recovers standard BCE; gamma=2 is typical
    
    Reference:
        Lin et al., "Focal Loss for Dense Object Detection" (ICCV 2017)
        https://arxiv.org/abs/1708.02002
    """
    
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            logits: [batch, 1] — raw model outputs (BEFORE sigmoid)
            targets: [batch, 1] — binary labels (0 or 1)
        
        Returns:
            loss: scalar — mean focal loss across batch
        
        Note:
            BCEWithLogitsLoss computes sigmoid internally, then applies
            focal weighting. Hard examples (low p_t) get higher weight.
        """
        # Compute standard BCE loss (sigmoid applied internally)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        
        # Compute p_t: probability of true class
        # If target=1, p_t = sigmoid(logit)
        # If target=0, p_t = 1 - sigmoid(logit)
        p_t = torch.exp(-bce)  # Invert: if BCE is high, p_t is low
        
        # Apply focal weighting: (1 - p_t)^gamma down-weights easy examples
        focal_weight = self.alpha * (1 - p_t) ** self.gamma
        
        # Return weighted loss
        return (focal_weight * bce).mean()


class WeightedBCE(nn.Module):
    """
    Weighted binary cross-entropy loss with positive class weighting.
    
    Simpler alternative to focal loss. Assigns higher loss weight to
    positive class (crossing) examples:
        BCE_weighted = BCE * pos_weight (for positive class)
    
    This helps balance the dataset when positives are rare.
    
    Args:
        pos_weight: Loss multiplier for positive class (default 1.5)
                   Higher values penalise false negatives more
    """
    
    def __init__(self, pos_weight: float = 1.5):
        super().__init__()
        self.pos_weight = torch.tensor([pos_weight])
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted BCE loss.
        
        Args:
            logits: [batch, 1] — raw model outputs
            targets: [batch, 1] — binary labels
        
        Returns:
            loss: scalar — mean weighted BCE loss
        
        Note:
            pos_weight is applied to positive class errors (target=1).
            This increases the penalty for missing crossings (false negatives).
        """
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight.to(logits.device)
        )


def get_loss(loss_type: str = "focal", **kwargs) -> nn.Module:
    """
    Factory function to instantiate loss functions by name.
    
    Args:
        loss_type: Name of loss ("focal", "weighted_bce", or "bce")
        **kwargs: Additional arguments passed to loss constructor
                 e.g., focal_alpha=0.75, focal_gamma=2.0
    
    Returns:
        loss_module: Instantiated loss function (nn.Module)
    
    Raises:
        ValueError: If loss_type is not recognised
    
    Usage:
        loss_fn = get_loss("focal", focal_alpha=0.75, focal_gamma=2.0)
        loss = loss_fn(model_logits, targets)
    """
    if loss_type == "focal":
        return FocalLoss(
            alpha=kwargs.get("focal_alpha", 0.75),
            gamma=kwargs.get("focal_gamma", 2.0),
        )
    elif loss_type == "weighted_bce":
        return WeightedBCE(pos_weight=kwargs.get("pos_weight", 1.5))
    elif loss_type == "bce":
        return nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
