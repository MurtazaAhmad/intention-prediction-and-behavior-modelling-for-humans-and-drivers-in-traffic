"""Main training loop for crossing intention prediction models.

This module provides the Trainer class which handles:
1. Forward passes through the model
2. Loss computation
3. Backpropagation and optimization
4. Validation and metric computation
5. Early stopping and checkpointing
6. Logging to tensorboard and console

The Trainer is model-agnostic: it works with any model that inherits
from BaseIntentionPredictor and follows the standard forward() signature.

Example:
    >>> from src.training.trainer import Trainer
    >>> model = LSTMBaseline()
    >>> config = {"lr": 0.001, "epochs": 100, ...}
    >>> trainer = Trainer(model, config)
    >>> train_loader = DataLoader(...)
    >>> val_loader = DataLoader(...)
    >>> best_metrics = trainer.fit(train_loader, val_loader)
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Any
from src.models.base import BaseIntentionPredictor
from src.training.losses import get_loss
from src.training.callbacks import EarlyStopping, ModelCheckpoint
from src.evaluation.metrics import compute_all_metrics
from src.utils.logger import get_logger


class Trainer:
    """
    Unified trainer for all 4 crossing intention prediction models.
    
    Handles the complete training pipeline: initialization, epoch iteration,
    validation, metric computation, early stopping, and checkpointing.
    
    Args:
        model: Instance of BaseIntentionPredictor (any of the 4 models)
        config: Dictionary with training hyperparameters:
            - lr (float): Learning rate
            - weight_decay (float): L2 regularization
            - loss_type (str): "focal", "weighted_bce", or "bce"
            - focal_alpha, focal_gamma (float): Focal loss params
            - scheduler_T_0 (int): Cosine annealing period
            - gradient_clip (float): Gradient clipping threshold
            - early_stopping_patience (int): Patience for early stopping
            - epochs (int): Maximum epochs
            - checkpoint_dir (str): Where to save checkpoints
            - model (str): Model name (for logging)
    
    Attributes:
        model: The neural network being trained
        device: GPU/CPU/MPS device
        optimizer: Adam optimizer
        loss_fn: Loss function (Focal, Weighted BCE, or BCE)
        scheduler: Cosine annealing LR scheduler
        early_stopping: Early stopping callback
        checkpoint: Model checkpointing callback
        logger: Logger for console and file output
    
    Example:
        >>> trainer = Trainer(model, config)
        >>> best_metrics = trainer.fit(train_loader, val_loader)
        >>> print(f"Best F1: {best_metrics['f1']:.4f}")
    """
    
    def __init__(self, model: BaseIntentionPredictor, config: dict[str, Any]):
        """
        Initialize trainer with model and configuration.
        
        Args:
            model: BaseIntentionPredictor instance
            config: Hyperparameter dictionary
        """
        self.model = model
        self.config = config
        
        # Device management: GPU > MPS > CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Optimizer: Adam with L2 regularization
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.get("lr", 0.001),
            weight_decay=config.get("weight_decay", 0.0001)
        )
        
        # Loss function with class imbalance handling
        self.loss_fn = get_loss(
            config.get("loss_type", "focal"),
            focal_alpha=config.get("focal_alpha", 0.75),
            focal_gamma=config.get("focal_gamma", 2.0),
            pos_weight=config.get("pos_weight", 1.5),
        )
        
        # Learning rate scheduler: cosine annealing with warm restarts
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=config.get("scheduler_T_0", 20),
            T_mult=1,
            eta_min=0
        )
        
        # Early stopping callback
        self.early_stopping = EarlyStopping(
            patience=config.get("early_stopping_patience", 15),
            min_delta=0.001
        )
        
        # Checkpointing callback
        self.checkpoint = ModelCheckpoint(
            config.get("checkpoint_dir", "results/checkpoints"),
            config.get("model", "model")
        )
        
        # Logging
        self.logger = get_logger("trainer")
        self.max_grad_norm = config.get("gradient_clip", 1.0)
        self.epochs = config.get("epochs", 100)
    
    def _train_epoch(self, loader: DataLoader) -> float:
        """
        Perform one training epoch.
        
        Args:
            loader: DataLoader with training batches
        
        Returns:
            Average loss for the epoch
        
        Steps:
            1. Set model to training mode
            2. Iterate over batches
            3. Forward pass
            4. Compute loss
            5. Backward pass
            6. Gradient clipping
            7. Optimizer step
            8. Return average loss
        """
        self.model.train()
        total_loss = 0.0
        
        for batch in tqdm(loader, desc="Training"):
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            ablate_ego = self.config.get("ablate_ego", False)
            ablate_action = self.config.get("ablate_action", False)
            ablate_context = self.config.get("ablate_context", False)

            logits = self.model(
                bb_seq=batch["bb_seq"],
                ego_speed_seq=None if ablate_ego else batch["ego_speed_seq"],
                context=None if ablate_context else batch["context"],
                action_seq=None if ablate_action else batch["action_seq"],
            )
            
            # Compute loss (handles sigmoid internally)
            loss = self.loss_fn(logits, batch["label"])
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping (prevents exploding gradients)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # Optimizer step
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(loader)
    
    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader) -> dict[str, float]:
        """
        Perform validation (no gradient updates).
        
        Args:
            loader: DataLoader with validation batches
        
        Returns:
            Dictionary with validation metrics:
                - val_loss: Average loss
                - accuracy, precision, recall, f1, auc
                - crossing_recall: Recall for crossing (safety metric)
        """
        self.model.eval()
        all_logits = []
        all_labels = []
        total_loss = 0.0
        
        for batch in loader:
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Forward pass (no gradients)
            ablate_ego = self.config.get("ablate_ego", False)
            ablate_action = self.config.get("ablate_action", False)
            ablate_context = self.config.get("ablate_context", False)

            logits = self.model(
                bb_seq=batch["bb_seq"],
                ego_speed_seq=None if ablate_ego else batch["ego_speed_seq"],
                context=None if ablate_context else batch["context"],
                action_seq=None if ablate_action else batch["action_seq"],
            )
            
            # Compute loss
            loss = self.loss_fn(logits, batch["label"])
            total_loss += loss.item()
            
            # Collect predictions and labels (move to CPU for metric computation)
            all_logits.append(torch.sigmoid(logits).cpu())
            all_labels.append(batch["label"].cpu())
        
        # Compute metrics
        probs = torch.cat(all_logits).numpy()
        labels = torch.cat(all_labels).numpy()
        metrics = compute_all_metrics(probs, labels)
        metrics["val_loss"] = total_loss / len(loader)
        
        return metrics
    
    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, Any]:
        """
        Train the model for multiple epochs with validation.
        
        Args:
            train_loader: DataLoader with training data
            val_loader: DataLoader with validation data
        
        Returns:
            best_metrics: Dictionary with best validation metrics
        
        Workflow:
            1. Iterate epochs
            2. Train epoch (forward, backward, optimize)
            3. Validate epoch (compute metrics, no updates)
            4. Update LR scheduler
            5. Save checkpoint if validation improves
            6. Check early stopping criterion
            7. Log progress
            8. Return best metrics
        """
        best_metrics = {}
        
        for epoch in range(1, self.epochs + 1):
            # ==================== Training ====================
            train_loss = self._train_epoch(train_loader)
            
            # ==================== Validation ====================
            val_metrics = self._val_epoch(val_loader)
            
            # ==================== LR Scheduling ====================
            self.scheduler.step()
            
            # ==================== Checkpointing ====================
            # Save model if validation F1 improved
            self.checkpoint(self.model, val_metrics["f1"], epoch)
            
            # ==================== Early Stopping ====================
            # Check if we should stop training
            if self.early_stopping(val_metrics["f1"]):
                self.logger.info(f"🛑 Early stopping at epoch {epoch}")
                break
            
            # ==================== Logging ====================
            if self.checkpoint.best_score == val_metrics["f1"]:
                # This was a best epoch, save metrics
                best_metrics = val_metrics
            
            self.logger.info(
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f} | "
                f"Val AUC: {val_metrics['auc']:.4f} | "
                f"Val Crossing Recall: {val_metrics['crossing_recall']:.4f}"
            )
        
        self.logger.info(f"✅ Training complete. Best F1: {best_metrics.get('f1', 0):.4f}")
        return best_metrics
