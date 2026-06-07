"""Model 1: LSTM Baseline — pedestrian bounding box sequence only, no vehicle dynamics or context.

This is the lower-bound baseline model. It only observes the pedestrian's bounding box
trajectory (position and velocity) and makes a crossing prediction. No ego-vehicle speed,
no scene context, no action labels. This tests whether BB motion alone is sufficient.

Architecture:
  BB sequence [B, T, 8] ──> BBEncoder (LSTM) ──> Classifier ──> Logit [B, 1]

Design rationale:
  - Single LSTM stream simplifies the model (minimal parameters)
  - Learns spatio-temporal patterns from pedestrian motion alone
  - Serves as ablation baseline for the other models
  - Expected performance: lower than interaction-aware models
    (since vehicle dynamics are ignored)
"""
import torch
import torch.nn as nn
from src.models.base import BaseIntentionPredictor
from src.models.modules.bb_encoder import BBEncoder
from src.models.modules.classifier import IntentionClassifier


class LSTMBaseline(BaseIntentionPredictor):
    """
    Single-stream LSTM baseline for crossing intention prediction.
    
    This model observes only pedestrian bounding box sequences and predicts crossing
    probability. It serves as the lower-bound performance baseline.
    
    Args:
        bb_input_dim (int): Bounding box feature dimension (default 8).
            Expected: [cx_norm, cy_norm, w_norm, h_norm, delta_cx, delta_cy, delta_w, delta_h]
        embed_dim (int): Embedding dimension after input projection (default 32).
        hidden_dim (int): LSTM hidden dimension (default 64).
        dropout (float): Dropout rate in classifier (default 0.3).
    
    Example:
        >>> model = LSTMBaseline(bb_input_dim=8, embed_dim=32, hidden_dim=64)
        >>> bb_seq = torch.randn(4, 15, 8)  # [batch, obs_len, features]
        >>> logits = model(bb_seq)
        >>> logits.shape
        torch.Size([4, 1])
    """
    
    def __init__(self, bb_input_dim: int = 8, embed_dim: int = 32,
                 hidden_dim: int = 64, dropout: float = 0.3):
        """
        Initialize LSTM Baseline.
        
        Args:
            bb_input_dim: Feature dimension of bounding box (typically 8:
                position, size, velocity)
            embed_dim: Embedding space for BB features before LSTM
            hidden_dim: LSTM hidden state dimension
            dropout: Dropout probability in classifier
        """
        super().__init__()
        
        # Single BB encoder
        self.bb_encoder = BBEncoder(
            input_dim=bb_input_dim,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim
        )
        
        # Classification head
        self.classifier = IntentionClassifier(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        self.hidden_dim = hidden_dim
    
    def forward(
        self,
        bb_seq: torch.Tensor,
        ego_speed_seq: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        action_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass: predict crossing probability from pedestrian BB sequence.
        
        This model deliberately ignores vehicle speed, scene context, and action labels
        to establish a baseline for feature importance comparison.
        
        Args:
            bb_seq: [batch_size, obs_len, 8] — normalized bounding box features
                    (position, size, velocity per frame)
            ego_speed_seq: Ignored (None or any value)
            context: Ignored (None or any value)
            action_seq: Ignored (None or any value)
        
        Returns:
            logits: [batch_size, 1] — raw logits BEFORE sigmoid
                    (loss function applies sigmoid internally)
        
        Shape validation:
            Input bb_seq: [B, T, 8] where B=batch, T=obs_len (typically 15)
            Output logits: [B, 1] ready for BCEWithLogitsLoss
        """
        # Encode pedestrian BB sequence
        # bb_encoder returns (output_sequence, final_hidden_state)
        # We use only the final hidden state for classification
        _, h_bb = self.bb_encoder(bb_seq)  # h_bb: [B, hidden_dim]
        
        # Classify based on final BB hidden state
        logits = self.classifier(h_bb)  # logits: [B, 1]
        
        return logits
