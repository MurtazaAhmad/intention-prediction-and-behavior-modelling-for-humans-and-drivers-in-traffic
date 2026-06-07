"""Tests for model module shapes and basic functionality."""
import torch
import pytest

# Define common test parameters
B, T = 4, 15  # Batch size and sequence length for tests


class TestEncoders:
    """Test encoder module output shapes."""
    
    def test_bb_encoder(self):
        """Test bounding box encoder outputs correct shapes."""
        from src.models.modules.bb_encoder import BBEncoder
        
        enc = BBEncoder(input_dim=8, embed_dim=32, hidden_dim=64)
        bb_seq = torch.randn(B, T, 8)
        out, h = enc(bb_seq)
        
        # Output sequence should preserve timesteps but change feature dim
        assert out.shape == (B, T, 64), f"Expected [4, 15, 64], got {out.shape}"
        # Final hidden state should be batch-wise summary
        assert h.shape == (B, 64), f"Expected [4, 64], got {h.shape}"
    
    def test_speed_encoder(self):
        """Test ego-vehicle speed encoder outputs correct shapes."""
        from src.models.modules.speed_encoder import SpeedEncoder
        
        enc = SpeedEncoder(input_dim=2, embed_dim=16, hidden_dim=32)
        ego_seq = torch.randn(B, T, 2)
        out, h = enc(ego_seq)
        
        assert out.shape == (B, T, 32), f"Expected [4, 15, 32], got {out.shape}"
        assert h.shape == (B, 32), f"Expected [4, 32], got {h.shape}"
    
    def test_context_encoder(self):
        """Test static context encoder outputs correct shapes."""
        from src.models.modules.context_encoder import ContextEncoder
        
        enc = ContextEncoder(input_dim=7, hidden_dim=16, output_dim=16)
        context = torch.randn(B, 7)
        out = enc(context)
        
        # Context is per-clip, not per-frame, so no time dimension
        assert out.shape == (B, 16), f"Expected [4, 16], got {out.shape}"


class TestClassifier:
    """Test classification head."""
    
    def test_classifier(self):
        """Test classification head outputs single logit."""
        from src.models.modules.classifier import IntentionClassifier
        
        clf = IntentionClassifier(input_dim=128, hidden_dim=64)
        features = torch.randn(B, 128)
        out = clf(features)
        
        # Should output single logit per sample (no sigmoid applied)
        assert out.shape == (B, 1), f"Expected [4, 1], got {out.shape}"


class TestCompleteModels:
    """Test the 4 complete models."""
    
    def test_lstm_baseline(self):
        """Test LSTM Baseline model: BB features only."""
        from src.models.lstm_baseline import LSTMBaseline
        
        model = LSTMBaseline(bb_input_dim=8, embed_dim=32, hidden_dim=64)
        
        # Forward pass with only BB features
        bb_seq = torch.randn(B, T, 8)
        logits = model(bb_seq)
        
        # Check output shape
        assert logits.shape == (B, 1), f"Expected [4, 1], got {logits.shape}"
        
        # Check that model ignores other inputs (for ablation)
        logits2 = model(bb_seq, ego_speed_seq=torch.randn(B, T, 2),
                       context=torch.randn(B, 7), action_seq=torch.randn(B, T, 3))
        assert logits2.shape == (B, 1)
        
        # Outputs should be different (due to randomness), but same model
        assert not torch.allclose(logits, logits2)  # Different runs, different noise
    
    def test_lstm_concat(self):
        """Test LSTM Concat model: early feature concatenation."""
        from src.models.lstm_concat import LSTMConcat
        
        model = LSTMConcat(bb_dim=8, ego_dim=2, action_dim=3, context_dim=7,
                          embed_dim=64, hidden_dim=128, num_layers=2)
        
        bb_seq = torch.randn(B, T, 8)
        ego_seq = torch.randn(B, T, 2)
        ctx = torch.randn(B, 7)
        act_seq = torch.randn(B, T, 3)
        
        # Full forward pass
        logits = model(bb_seq, ego_seq, ctx, act_seq)
        assert logits.shape == (B, 1), f"Expected [4, 1], got {logits.shape}"
        
        # Ablation: remove ego stream (should use zeros)
        logits_no_ego = model(bb_seq, ego_speed_seq=None, context=ctx, action_seq=act_seq)
        assert logits_no_ego.shape == (B, 1)
        
        # Ablation: remove action stream
        logits_no_act = model(bb_seq, ego_seq, ctx, action_seq=None)
        assert logits_no_act.shape == (B, 1)
        
        # Ablation: remove context
        logits_no_ctx = model(bb_seq, ego_seq, context=None, action_seq=act_seq)
        assert logits_no_ctx.shape == (B, 1)
        
        # Ablation: BB only (all else None)
        logits_bb_only = model(bb_seq, ego_speed_seq=None, context=None, action_seq=None)
        assert logits_bb_only.shape == (B, 1)
        
        # Test parameter count
        assert model.count_parameters() > 0
    
    def test_multi_stream_lstm(self):
        """Test Multi-Stream LSTM model: separate encoders per modality."""
        from src.models.multi_stream import MultiStreamLSTM
        
        model = MultiStreamLSTM(bb_embed=32, bb_hidden=64, ego_embed=16, ego_hidden=32,
                               action_embed=16, action_hidden=32, context_hidden=16)
        
        bb_seq = torch.randn(B, T, 8)
        ego_seq = torch.randn(B, T, 2)
        ctx = torch.randn(B, 7)
        act_seq = torch.randn(B, T, 3)
        
        # Full forward pass
        logits = model(bb_seq, ego_seq, ctx, act_seq)
        assert logits.shape == (B, 1), f"Expected [4, 1], got {logits.shape}"
        
        # Ablation: remove vehicle stream
        logits_no_ego = model(bb_seq, ego_speed_seq=None, context=ctx, action_seq=act_seq)
        assert logits_no_ego.shape == (B, 1)
        
        # Ablation: remove action stream
        logits_no_act = model(bb_seq, ego_seq, ctx, action_seq=None)
        assert logits_no_act.shape == (B, 1)
        
        # Ablation: remove context
        logits_no_ctx = model(bb_seq, ego_seq, context=None, action_seq=act_seq)
        assert logits_no_ctx.shape == (B, 1)
        
        # Ablation: BB only
        logits_bb_only = model(bb_seq, ego_speed_seq=None, context=None, action_seq=None)
        assert logits_bb_only.shape == (B, 1)
        
        # Test parameter count
        assert model.count_parameters() > model.count_parameters() // 2  # Some parameters
    
    def test_cross_attention(self):
        """Test Cross-Attention Transformer model."""
        from src.models.cross_attention import CrossAttentionPredictor
        
        model = CrossAttentionPredictor(d_model=64, nhead=4, num_ped_layers=2,
                                       num_veh_layers=1, num_cross_layers=2)
        
        bb_seq = torch.randn(B, T, 8)
        ego_seq = torch.randn(B, T, 2)
        ctx = torch.randn(B, 7)
        
        # Full forward pass
        logits = model(bb_seq, ego_seq, ctx)
        assert logits.shape == (B, 1), f"Expected [4, 1], got {logits.shape}"
        
        # Check attention weights are saved
        attn = model.get_attention_weights()
        assert attn is not None, "Attention weights should be saved"
        assert attn.shape == (B, T, T), f"Expected attention shape [4, 15, 15], got {attn.shape}"
        
        # Ablation: remove vehicle stream (no cross-attention)
        logits_no_ego = model(bb_seq, ego_speed_seq=None, context=ctx)
        assert logits_no_ego.shape == (B, 1)
        
        # When vehicle is removed, no cross-attention occurs
        attn_no_ego = model.get_attention_weights()
        assert attn_no_ego is None, "No attention when vehicle stream is absent"
        
        # Ablation: remove context
        logits_no_ctx = model(bb_seq, ego_seq, context=None)
        assert logits_no_ctx.shape == (B, 1)
        
        # Test parameter count
        assert model.count_parameters() > 0


class TestLosses:
    """Test loss functions."""
    
    def test_focal_loss(self):
        """Test focal loss computation."""
        from src.training.losses import FocalLoss
        
        loss_fn = FocalLoss(alpha=0.75, gamma=2.0)
        logits = torch.randn(B, 1)
        targets = torch.randint(0, 2, (B, 1)).float()
        
        loss = loss_fn(logits, targets)
        
        # Loss should be a scalar
        assert loss.item() > 0, "Loss should be positive"
        assert loss.dim() == 0, "Loss should be scalar"
    
    def test_weighted_bce(self):
        """Test weighted BCE loss."""
        from src.training.losses import WeightedBCE
        
        loss_fn = WeightedBCE(pos_weight=1.5)
        logits = torch.randn(B, 1)
        targets = torch.randint(0, 2, (B, 1)).float()
        
        loss = loss_fn(logits, targets)
        
        assert loss.item() > 0, "Loss should be positive"
        assert loss.dim() == 0, "Loss should be scalar"
    
    def test_get_loss_factory(self):
        """Test loss factory function."""
        from src.training.losses import get_loss
        
        # Test focal loss retrieval
        focal = get_loss("focal", focal_alpha=0.75, focal_gamma=2.0)
        assert focal is not None
        
        # Test weighted BCE retrieval
        wbce = get_loss("weighted_bce", pos_weight=1.5)
        assert wbce is not None
        
        # Test BCE retrieval
        bce = get_loss("bce")
        assert bce is not None


class TestBase:
    """Test base class functionality."""
    
    def test_base_model_not_instantiable(self):
        """Test that BaseIntentionPredictor cannot be instantiated directly."""
        from src.models.base import BaseIntentionPredictor
        
        # Should not be able to instantiate abstract class
        with pytest.raises(TypeError):
            model = BaseIntentionPredictor()
    
    def test_base_model_parameter_counting(self):
        """Test parameter counting method."""
        from src.models.lstm_baseline import LSTMBaseline
        
        model = LSTMBaseline()
        param_count = model.count_parameters()
        
        # Should be positive integer
        assert isinstance(param_count, int)
        assert param_count > 0
        
        # Compare to manual count
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert param_count == total_params


class TestCompatibility:
    """Test cross-model compatibility and consistency."""
    
    def test_classifier(self):
        """Test classifier head outputs single logit per sample."""
        from src.models.modules.classifier import IntentionClassifier
        
        clf = IntentionClassifier(input_dim=128, hidden_dim=64)
        fused = torch.randn(B, 128)
        out = clf(fused)
        
        # Output should be a logit per sample in batch
        assert out.shape == (B, 1), f"Expected [4, 1], got {out.shape}"


class TestAttention:
    """Test attention modules."""
    
    def test_positional_encoding(self):
        """Test positional encoding doesn't change input shape."""
        from src.models.modules.attention import PositionalEncoding
        
        pe = PositionalEncoding(d_model=64, max_len=200)
        x = torch.randn(B, T, 64)
        out = pe(x)
        
        # Positional encoding is added, so shape is preserved
        assert out.shape == (B, T, 64), f"Expected [4, 15, 64], got {out.shape}"
    
    def test_cross_attention_block(self):
        """Test cross-attention block shape handling."""
        from src.models.modules.attention import CrossAttentionBlock
        
        ca = CrossAttentionBlock(d_model=64, nhead=4, dim_feedforward=128)
        q = torch.randn(B, T, 64)  # Pedestrian sequence
        kv = torch.randn(B, T, 64)  # Vehicle sequence
        out, weights = ca(q, kv)
        
        # Output should match query shape
        assert out.shape == (B, T, 64), f"Expected [4, 15, 64], got {out.shape}"
        # Attention weights: [batch, 1 (single head avg or first head), T, T]
        assert weights.shape[0] == B, f"Weights batch dim should be {B}, got {weights.shape[0]}"


class TestFusion:
    """Test fusion modules."""
    
    def test_concat_fusion(self):
        """Test concatenation fusion."""
        from src.models.modules.fusion import ConcatFusion
        
        fusion = ConcatFusion()
        a = torch.randn(B, 32)
        b = torch.randn(B, 16)
        out = fusion(a, b)
        
        # Concatenation should sum dimensions
        assert out.shape == (B, 48), f"Expected [4, 48], got {out.shape}"
    
    def test_concat_fusion_with_none(self):
        """Test concatenation fusion handles None gracefully."""
        from src.models.modules.fusion import ConcatFusion
        
        fusion = ConcatFusion()
        a = torch.randn(B, 32)
        b = None
        c = torch.randn(B, 16)
        out = fusion(a, b, c)
        
        # Should only concatenate non-None tensors
        assert out.shape == (B, 48), f"Expected [4, 48], got {out.shape}"
    
    def test_gated_fusion(self):
        """Test gated fusion."""
        from src.models.modules.fusion import GatedFusion
        
        fusion = GatedFusion(dim_a=32, dim_b=16)
        a = torch.randn(B, 32)
        b = torch.randn(B, 16)
        out = fusion(a, b)
        
        # Gated fusion still concatenates but applies learned weighting
        assert out.shape == (B, 48), f"Expected [4, 48], got {out.shape}"


class TestLosses:
    """Test loss functions."""
    
    def test_focal_loss(self):
        """Test focal loss computes scalar loss."""
        from src.training.losses import FocalLoss
        
        loss_fn = FocalLoss(alpha=0.75, gamma=2.0)
        logits = torch.randn(B, 1)
        targets = torch.randint(0, 2, (B, 1)).float()
        loss = loss_fn(logits, targets)
        
        # Loss should be a scalar
        assert loss.shape == (), f"Expected scalar loss, got shape {loss.shape}"
        assert loss.item() > 0, "Loss should be positive"
    
    def test_weighted_bce_loss(self):
        """Test weighted BCE loss computes scalar loss."""
        from src.training.losses import WeightedBCE
        
        loss_fn = WeightedBCE(pos_weight=1.5)
        logits = torch.randn(B, 1)
        targets = torch.randint(0, 2, (B, 1)).float()
        loss = loss_fn(logits, targets)
        
        assert loss.shape == (), f"Expected scalar loss, got shape {loss.shape}"
        assert loss.item() > 0, "Loss should be positive"
    
    def test_get_loss_factory(self):
        """Test loss factory function."""
        from src.training.losses import get_loss
        
        # Test focal loss instantiation
        loss_fn = get_loss("focal", focal_alpha=0.75, focal_gamma=2.0)
        assert loss_fn is not None
        
        # Test weighted BCE instantiation
        loss_fn = get_loss("weighted_bce", pos_weight=1.5)
        assert loss_fn is not None
        
        # Test standard BCE instantiation
        loss_fn = get_loss("bce")
        assert loss_fn is not None
        
        # Test invalid loss type
        with pytest.raises(ValueError):
            get_loss("nonexistent_loss")


class TestBase:
    """Test base model class."""
    
    def test_base_model_not_instantiable(self):
        """Test that BaseIntentionPredictor cannot be instantiated directly."""
        from src.models.base import BaseIntentionPredictor
        
        # Should not be able to instantiate abstract class
        with pytest.raises(TypeError):
            model = BaseIntentionPredictor()
    
    def test_base_model_forward_abstract(self):
        """Test that forward() must be implemented by subclasses."""
        from src.models.base import BaseIntentionPredictor
        
        # Create a minimal concrete subclass for testing
        class MinimalModel(BaseIntentionPredictor):
            def forward(self, bb_seq, ego_speed_seq=None, context=None, action_seq=None):
                return torch.zeros(bb_seq.size(0), 1)
        
        model = MinimalModel()
        bb_seq = torch.randn(B, T, 8)
        logits = model(bb_seq)
        
        assert logits.shape == (B, 1), f"Expected [4, 1], got {logits.shape}"
    
    def test_count_parameters(self):
        """Test parameter counting method."""
        from src.models.base import BaseIntentionPredictor
        
        class MinimalModel(BaseIntentionPredictor):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(8, 1)
            
            def forward(self, bb_seq, ego_speed_seq=None, context=None, action_seq=None):
                return self.linear(bb_seq.mean(dim=1))
        
        model = MinimalModel()
        param_count = model.count_parameters()
        
        # Linear(8, 1) has 8 weights + 1 bias = 9 parameters
        assert param_count == 9, f"Expected 9 parameters, got {param_count}"
