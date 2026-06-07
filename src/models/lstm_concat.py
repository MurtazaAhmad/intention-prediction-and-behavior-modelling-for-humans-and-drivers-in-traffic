"""Model 2: LSTM with Early Concatenation of all features.

Early fusion strategy: concatenate pedestrian BB, ego speed, and action sequences
at the input, then feed through a single LSTM. Scene context is added after LSTM encoding.

Architecture:
  [BB, ego_speed, action] concatenated ──> Single LSTM ──> + Context ──> Classifier ──> Logit

Design rationale:
  - Single LSTM learns joint representation from all temporal sequences
  - Simplest fusion approach (just stack tensors)
  - Tests: can a single LSTM learn multimodal patterns from raw concatenation?
  - Expected performance: better than baseline (has vehicle + action info)
  - Compared to multi-stream: no modality-specific encoding (parameter efficiency)
"""
import torch
import torch.nn as nn
from src.models.base import BaseIntentionPredictor
from src.models.modules.classifier import IntentionClassifier


class LSTMConcat(BaseIntentionPredictor):
    """
    Early concatenation model: merge all temporal features before LSTM.
    
    This model concatenates pedestrian BB, ego speed, and action sequences
    along the feature dimension, then processes with a single LSTM.
    Context is concatenated after encoding.
    
    Args:
        bb_dim (int): BB feature dimension (default 8).
        ego_dim (int): Ego speed feature dimension (default 2).
        action_dim (int): Action feature dimension (default 3).
        context_dim (int): Scene context dimension (default 7).
        embed_dim (int): Embedding dimension after input projection (default 64).
        hidden_dim (int): LSTM hidden dimension (default 128).
        num_layers (int): Number of LSTM layers (default 2).
        dropout (float): Dropout rate (default 0.3).
    
    Example:
        >>> model = LSTMConcat()
        >>> bb_seq = torch.randn(4, 15, 8)
        >>> ego_seq = torch.randn(4, 15, 2)
        >>> ctx = torch.randn(4, 7)
        >>> act_seq = torch.randn(4, 15, 3)
        >>> logits = model(bb_seq, ego_seq, ctx, act_seq)
        >>> logits.shape
        torch.Size([4, 1])
    """
    
    def __init__(self, bb_dim: int = 8, ego_dim: int = 2, action_dim: int = 3,
                 context_dim: int = 7, embed_dim: int = 64, hidden_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.3):
        """
        Initialize LSTM Concat model.
        
        Args:
            bb_dim: Bounding box feature dimension
            ego_dim: Ego vehicle speed dimension
            action_dim: Pedestrian action feature dimension
            context_dim: Scene context dimension
            embed_dim: Embedding space before LSTM
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers (stacked)
            dropout: Dropout rate
        """
        super().__init__()
        
        # Total input: concatenate all temporal features
        total_temporal_input = bb_dim + ego_dim + action_dim  # 8 + 2 + 3 = 13
        
        # Project concatenated input to embedding space
        self.embedding = nn.Linear(total_temporal_input, embed_dim)
        
        # LSTM processes all features jointly
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0  # Only if stacking multiple layers
        )
        
        # Classification head: hidden_state + context → logit
        classifier_input = hidden_dim + context_dim  # 128 + 7 = 135
        self.classifier = IntentionClassifier(
            input_dim=classifier_input,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        # Store for ablation (filling zeros when features are missing)
        self.ego_dim = ego_dim
        self.action_dim = action_dim
        self.context_dim = context_dim
    
    def forward(
        self,
        bb_seq: torch.Tensor,
        ego_speed_seq: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        action_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass: predict crossing probability from concatenated multimodal features.
        
        Args:
            bb_seq: [batch_size, obs_len, 8] — pedestrian bounding box features
            ego_speed_seq: [batch_size, obs_len, 2] — vehicle speed/acceleration (optional)
            context: [batch_size, 7] — scene context features (optional)
            action_seq: [batch_size, obs_len, 3] — pedestrian action labels (optional)
        
        Returns:
            logits: [batch_size, 1] — raw logits BEFORE sigmoid
        
        Ablation support:
            - If ego_speed_seq is None, zeros are used (feature dropout)
            - If action_seq is None, zeros are used
            - If context is None, zeros are used
            This allows measuring feature importance.
        """
        batch_size = bb_seq.size(0)
        device = bb_seq.device
        
        # Start with BB sequence (always present)
        feature_parts = [bb_seq]  # [B, T, 8]
        
        # Add ego speed (or zeros if ablated)
        if ego_speed_seq is not None:
            feature_parts.append(ego_speed_seq)  # [B, T, 2]
        else:
            # Ablation: zero out this stream
            feature_parts.append(torch.zeros(batch_size, bb_seq.size(1), self.ego_dim, device=device))
        
        # Add action features (or zeros if ablated)
        if action_seq is not None:
            feature_parts.append(action_seq)  # [B, T, 3]
        else:
            # Ablation: zero out this stream
            feature_parts.append(torch.zeros(batch_size, bb_seq.size(1), self.action_dim, device=device))
        
        # Concatenate all temporal features
        x = torch.cat(feature_parts, dim=-1)  # [B, T, 13]
        
        # Project to embedding space
        x = self.embedding(x)  # [B, T, embed_dim]
        
        # Pass through LSTM
        _, (h_n, _) = self.lstm(x)  # h_n: [num_layers, B, hidden_dim]
        
        # Extract final hidden state from the last LSTM layer
        h_final = h_n[-1]  # [B, hidden_dim]
        
        # Concatenate context features (or zeros if ablated)
        if context is not None:
            h_final = torch.cat([h_final, context], dim=-1)  # [B, hidden_dim + context_dim]
        else:
            # Ablation: zero out context
            context_zeros = torch.zeros(batch_size, self.context_dim, device=device)
            h_final = torch.cat([h_final, context_zeros], dim=-1)
        
        # Classify
        logits = self.classifier(h_final)  # [B, 1]
        
        return logits
