"""Model 3: Multi-Stream LSTM with late fusion.

Late fusion strategy: separate LSTM encoders for each feature modality
(pedestrian, vehicle, actions), then concatenate final hidden states,
add context, and classify.

Architecture:
  BB seq     ──> BB LSTM     ──┐
  Speed seq  ──> Speed LSTM  ├─> Concat ──> + Context ──> Classifier ──> Logit
  Action seq ──> Action LSTM ──┘

Design rationale:
  - Each modality gets its own representation learner
  - Late fusion (after encoding) preserves modality-specific patterns
  - More parameters than early concat, but potentially better specialisation
  - Tests: does modality-specific encoding improve over joint learning?
  - Expected performance: comparable to or better than early concat
"""
import torch
import torch.nn as nn
from src.models.base import BaseIntentionPredictor
from src.models.modules.bb_encoder import BBEncoder
from src.models.modules.speed_encoder import SpeedEncoder
from src.models.modules.context_encoder import ContextEncoder
from src.models.modules.classifier import IntentionClassifier


class MultiStreamLSTM(BaseIntentionPredictor):
    """
    Multi-stream LSTM model with modality-specific encoders.
    
    Each feature stream (BB, speed, actions) is encoded by its own LSTM,
    then the final hidden states are concatenated and classified.
    
    Args:
        bb_embed (int): BB embedding dimension (default 32).
        bb_hidden (int): BB LSTM hidden dimension (default 64).
        ego_embed (int): Ego speed embedding dimension (default 16).
        ego_hidden (int): Ego speed LSTM hidden dimension (default 32).
        action_embed (int): Action embedding dimension (default 16).
        action_hidden (int): Action LSTM hidden dimension (default 32).
        context_hidden (int): Context encoder output dimension (default 16).
        context_dim (int): Input context dimension (default 7).
        classifier_hidden (int): Classifier hidden dimension (default 64).
        dropout (float): Dropout rate (default 0.3).
    
    Example:
        >>> model = MultiStreamLSTM()
        >>> bb_seq = torch.randn(4, 15, 8)
        >>> ego_seq = torch.randn(4, 15, 2)
        >>> ctx = torch.randn(4, 7)
        >>> act_seq = torch.randn(4, 15, 3)
        >>> logits = model(bb_seq, ego_seq, ctx, act_seq)
        >>> logits.shape
        torch.Size([4, 1])
    """
    
    def __init__(self, bb_embed: int = 32, bb_hidden: int = 64,
                 ego_embed: int = 16, ego_hidden: int = 32,
                 action_embed: int = 16, action_hidden: int = 32,
                 context_hidden: int = 16, context_dim: int = 7,
                 classifier_hidden: int = 64, dropout: float = 0.3):
        """
        Initialize Multi-Stream LSTM.
        
        Args:
            bb_embed: Embedding dimension for BB features
            bb_hidden: Hidden dimension for BB LSTM
            ego_embed: Embedding dimension for ego speed
            ego_hidden: Hidden dimension for speed LSTM
            action_embed: Embedding dimension for actions
            action_hidden: Hidden dimension for action LSTM
            context_hidden: Output dimension of context encoder
            context_dim: Input context dimension
            classifier_hidden: Hidden dimension in classifier
            dropout: Dropout rate
        """
        super().__init__()
        
        # Stream 1: Pedestrian bounding box
        self.bb_encoder = BBEncoder(
            input_dim=8,
            embed_dim=bb_embed,
            hidden_dim=bb_hidden
        )
        
        # Stream 2: Ego vehicle speed
        self.speed_encoder = SpeedEncoder(
            input_dim=2,
            embed_dim=ego_embed,
            hidden_dim=ego_hidden
        )
        
        # Stream 3: Pedestrian actions
        # Action features are already 3-dim (one-hot walk/stand/look)
        self.action_embed = nn.Linear(3, action_embed)
        self.action_lstm = nn.LSTM(
            input_size=action_embed,
            hidden_size=action_hidden,
            batch_first=True
        )
        
        # Context encoder: static scene features
        self.context_encoder = ContextEncoder(
            input_dim=context_dim,
            hidden_dim=context_hidden,
            output_dim=context_hidden
        )
        
        # Fusion: concatenate all hidden states
        total_fused_dim = bb_hidden + ego_hidden + action_hidden + context_hidden
        
        # Classification head
        self.classifier = IntentionClassifier(
            input_dim=total_fused_dim,
            hidden_dim=classifier_hidden,
            dropout=dropout
        )
        
        # Store dimensions for ablation (filling zeros)
        self.ego_hidden = ego_hidden
        self.action_hidden = action_hidden
        self.context_hidden = context_hidden
    
    def forward(
        self,
        bb_seq: torch.Tensor,
        ego_speed_seq: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        action_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass: predict crossing probability using multi-stream encoders.
        
        Args:
            bb_seq: [batch_size, obs_len, 8] — pedestrian bounding box
            ego_speed_seq: [batch_size, obs_len, 2] — vehicle speed/acceleration (optional)
            context: [batch_size, 7] — scene context (optional)
            action_seq: [batch_size, obs_len, 3] — pedestrian actions (optional)
        
        Returns:
            logits: [batch_size, 1] — raw logits BEFORE sigmoid
        
        Modular design:
            Each stream can be independently ablated (set to None).
            Missing streams are replaced with zeros.
        """
        batch_size = bb_seq.size(0)
        device = bb_seq.device
        
        # ==================== Stream 1: Pedestrian BB ====================
        _, h_bb = self.bb_encoder(bb_seq)  # [B, bb_hidden]
        
        # ==================== Stream 2: Ego Vehicle Speed ====================
        if ego_speed_seq is not None:
            _, h_ego = self.speed_encoder(ego_speed_seq)  # [B, ego_hidden]
        else:
            # Ablation: zero out vehicle stream
            h_ego = torch.zeros(batch_size, self.ego_hidden, device=device)
        
        # ==================== Stream 3: Pedestrian Actions ====================
        if action_seq is not None:
            # Project action features to embedding space
            a = self.action_embed(action_seq)  # [B, T, action_embed]
            # Pass through LSTM
            _, (h_act, _) = self.action_lstm(a)  # h_act: [1, B, action_hidden]
            h_act = h_act.squeeze(0)  # [B, action_hidden]
        else:
            # Ablation: zero out action stream
            h_act = torch.zeros(batch_size, self.action_hidden, device=device)
        
        # ==================== Static Context ====================
        if context is not None:
            h_ctx = self.context_encoder(context)  # [B, context_hidden]
        else:
            # Ablation: zero out context
            h_ctx = torch.zeros(batch_size, self.context_hidden, device=device)
        
        # ==================== Late Fusion ====================
        # Concatenate all hidden states
        fused = torch.cat([h_bb, h_ego, h_act, h_ctx], dim=-1)  # [B, total_fused_dim]
        
        # ==================== Classification ====================
        logits = self.classifier(fused)  # [B, 1]
        
        return logits
