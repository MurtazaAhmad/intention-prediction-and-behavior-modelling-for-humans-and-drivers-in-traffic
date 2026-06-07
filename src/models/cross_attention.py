"""Model 4: Cross-Attention Transformer with Pedestrian-to-Vehicle Attention.

Multi-head cross-attention strategy: pedestrian BB sequence is encoded with
self-attention, vehicle speed sequence is encoded with self-attention, then
pedestrian attends to vehicle via cross-attention blocks. This allows
interpretable analysis of which vehicle dynamics influence crossing.

Architecture:
  BB seq       ──> Embed + PosBenc ──> Ped Self-Attention ──┐
                                                              ├─> Cross-Attention ──> Pool ──> + Context ──> Classifier ──> Logit
  Speed seq    ──> Embed + PosBenc ──> Veh Self-Attention ──┘

Design rationale:
  - Transformers capture long-range dependencies better than LSTMs
  - Cross-attention is explicitly interpretable (can visualise attention weights)
  - Positional encoding provides absolute/relative temporal position
  - Tests: does explicit cross-attention outperform implicit fusion?
  - Expected performance: potentially best if vehicle dynamics are critical
  - Ablation: can remove vehicle stream to measure its importance
"""
import torch
import torch.nn as nn
from src.models.base import BaseIntentionPredictor
from src.models.modules.attention import PositionalEncoding, CrossAttentionBlock
from src.models.modules.context_encoder import ContextEncoder
from src.models.modules.classifier import IntentionClassifier


class CrossAttentionPredictor(BaseIntentionPredictor):
    """
    Cross-attention Transformer model for pedestrian crossing prediction.
    
    Uses Transformer self-attention for each modality, then cross-attention
    to let pedestrian attend to vehicle dynamics. Provides interpretable
    attention weights showing temporal interactions.
    
    Args:
        d_model (int): Transformer embedding/hidden dimension (default 64).
        nhead (int): Number of attention heads (default 4).
        num_ped_layers (int): Number of pedestrian self-attention layers (default 2).
        num_veh_layers (int): Number of vehicle self-attention layers (default 1).
        num_cross_layers (int): Number of cross-attention layers (default 2).
        dim_feedforward (int): FFN intermediate dimension (default 128).
        context_dim (int): Scene context dimension (default 7).
        context_hidden (int): Context encoder output dimension (default 16).
        classifier_hidden (int): Classifier hidden dimension (default 64).
        dropout (float): Dropout rate (default 0.1).
    
    Example:
        >>> model = CrossAttentionPredictor()
        >>> bb_seq = torch.randn(4, 15, 8)
        >>> ego_seq = torch.randn(4, 15, 2)
        >>> ctx = torch.randn(4, 7)
        >>> logits = model(bb_seq, ego_seq, ctx)
        >>> logits.shape
        torch.Size([4, 1])
        >>> attn_weights = model.get_attention_weights()  # [B, T, T]
    """
    
    def __init__(self, d_model: int = 64, nhead: int = 4,
                 num_ped_layers: int = 2, num_veh_layers: int = 1,
                 num_cross_layers: int = 2, dim_feedforward: int = 128,
                 context_dim: int = 7, context_hidden: int = 16,
                 classifier_hidden: int = 64, dropout: float = 0.1):
        """
        Initialize Cross-Attention Transformer.
        
        Args:
            d_model: Embedding dimension for all Transformer layers
            nhead: Number of attention heads
            num_ped_layers: Stacked pedestrian self-attention layers
            num_veh_layers: Stacked vehicle self-attention layers
            num_cross_layers: Stacked cross-attention layers (ped queries vehicle)
            dim_feedforward: FFN hidden dimension in each Transformer layer
            context_dim: Static context input dimension
            context_hidden: Context encoder output dimension
            classifier_hidden: Classifier MLP hidden dimension
            dropout: Dropout for regularisation
        """
        super().__init__()
        
        # ==================== Input Projections ====================
        # Project raw BB features to d_model dimension
        self.bb_project = nn.Linear(8, d_model)
        # Project raw ego speed features to d_model dimension
        self.ego_project = nn.Linear(2, d_model)
        
        # Positional encoding (sinusoidal)
        self.pos_enc = PositionalEncoding(d_model)
        
        # ==================== Pedestrian Self-Attention ====================
        # Pedestrian stream learns its own spatiotemporal patterns
        ped_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.ped_encoder = nn.TransformerEncoder(ped_layer, num_ped_layers)
        
        # ==================== Vehicle Self-Attention ====================
        # Vehicle stream learns its own temporal patterns
        veh_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.veh_encoder = nn.TransformerEncoder(veh_layer, num_veh_layers)
        
        # ==================== Cross-Attention Layers ====================
        # THE KEY COMPONENT: pedestrian attends to vehicle
        # This allows modelling how vehicle dynamics influence crossing intent
        self.cross_attn_layers = nn.ModuleList([
            CrossAttentionBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_cross_layers)
        ])
        
        # ==================== Context Encoding ====================
        # Static scene features (not temporal)
        self.context_encoder = ContextEncoder(
            input_dim=context_dim,
            hidden_dim=context_hidden,
            output_dim=context_hidden
        )
        
        # ==================== Classification Head ====================
        # Final MLP: fused features → logit
        self.classifier = IntentionClassifier(
            input_dim=d_model + context_hidden,
            hidden_dim=classifier_hidden,
            dropout=dropout
        )
        
        # Store dimensions for ablation
        self.d_model = d_model
        self.context_hidden = context_hidden
        
        # Save attention weights for interpretability
        self._last_attn_weights = None
    
    def forward(
        self,
        bb_seq: torch.Tensor,
        ego_speed_seq: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        action_seq: torch.Tensor | None = None,  # Ignored in this model
    ) -> torch.Tensor:
        """
        Forward pass: predict crossing probability with interpretable cross-attention.
        
        Args:
            bb_seq: [batch_size, obs_len, 8] — pedestrian bounding box
            ego_speed_seq: [batch_size, obs_len, 2] — vehicle speed/acceleration (optional)
            context: [batch_size, 7] — scene context (optional)
            action_seq: Ignored (not used in this model)
        
        Returns:
            logits: [batch_size, 1] — raw logits BEFORE sigmoid
        
        Interpretability:
            Use get_attention_weights() after forward pass to retrieve
            attention heatmap [B, T, T] showing which timesteps the model
            focuses on for each prediction.
        """
        batch_size = bb_seq.size(0)
        device = bb_seq.device
        
        # ==================== Encode Pedestrian ====================
        # Project and add positional encoding
        ped = self.pos_enc(self.bb_project(bb_seq))  # [B, T, d_model]
        
        # Self-attention: allow BB features to interact across time
        ped = self.ped_encoder(ped)  # [B, T, d_model]
        
        # ==================== Encode Vehicle (if present) ====================
        if ego_speed_seq is not None:
            # Project and add positional encoding
            veh = self.pos_enc(self.ego_project(ego_speed_seq))  # [B, T, d_model]
            
            # Self-attention: allow speed features to interact across time
            veh = self.veh_encoder(veh)  # [B, T, d_model]
            
            # ==================== Cross-Attention ====================
            # THE CORE INTERACTION: pedestrian attends to vehicle
            # Query: pedestrian representation (what we're predicting from)
            # Key/Value: vehicle representation (what influences the prediction)
            for cross_layer in self.cross_attn_layers:
                ped, attn_w = cross_layer(ped, veh)
            
            # Save attention weights for visualisation/interpretability
            self._last_attn_weights = attn_w  # [B, T, T]
        else:
            # Ablation: no vehicle stream, so no cross-attention
            self._last_attn_weights = None
        
        # ==================== Temporal Pooling ====================
        # Average pool over time dimension to get a single vector per sample
        ped_pooled = ped.mean(dim=1)  # [B, d_model]
        
        # ==================== Add Context ====================
        if context is not None:
            ctx = self.context_encoder(context)  # [B, context_hidden]
            fused = torch.cat([ped_pooled, ctx], dim=-1)  # [B, d_model + context_hidden]
        else:
            # Ablation: zero out context
            ctx_zeros = torch.zeros(batch_size, self.context_hidden, device=device)
            fused = torch.cat([ped_pooled, ctx_zeros], dim=-1)
        
        # ==================== Classification ====================
        logits = self.classifier(fused)  # [B, 1]
        
        return logits
    
    def get_attention_weights(self) -> torch.Tensor | None:
        """
        Retrieve the last cross-attention weights.
        
        Returns:
            [batch_size, obs_len, obs_len] attention heatmap, or None if
            vehicle stream was not used. Can be visualised to show which
            vehicle timesteps influence each prediction.
        
        Usage:
            >>> model = CrossAttentionPredictor()
            >>> logits = model(bb_seq, ego_seq)
            >>> attn = model.get_attention_weights()  # [B, T, T]
            >>> import matplotlib.pyplot as plt
            >>> plt.imshow(attn[0].cpu().numpy(), cmap='hot')
        """
        return self._last_attn_weights
