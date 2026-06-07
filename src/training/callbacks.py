"""Training callbacks: early stopping, checkpointing, and metric tracking.

These utilities handle the common patterns during training:
1. EarlyStopping: Stop training if validation metric plateaus
2. ModelCheckpoint: Save model checkpoints when validation improves
3. Can be combined for typical training workflows

Example:
    >>> early_stop = EarlyStopping(patience=15, min_delta=0.001)
    >>> checkpoint = ModelCheckpoint("results/checkpoints", "model_name")
    >>>
    >>> for epoch in range(100):
    ...     val_metric = train_epoch()  # Should be F1, AUC, etc. (higher is better)
    ...     checkpoint(model, val_metric, epoch)
    ...     if early_stop(val_metric):
    ...         print(f"Early stop at epoch {epoch}")
    ...         break
"""
import torch
from pathlib import Path


class EarlyStopping:
    """
    Early stopping callback: halt training if validation metric plateaus.
    
    Monitors a metric (e.g., F1 score) and stops training if it doesn't improve
    for a specified number of epochs (patience). Useful to prevent overfitting.
    
    Args:
        patience (int): Number of epochs without improvement before stopping (default 15).
        min_delta (float): Minimum improvement threshold (default 0.001).
            New metric must be > best_metric + min_delta to count as improvement.
    
    Attributes:
        best_score: Highest metric value seen so far
        counter: Number of epochs without improvement
        should_stop: Flag indicating training should stop
    
    Example:
        >>> early_stop = EarlyStopping(patience=10)
        >>> for epoch in range(100):
        ...     val_f1 = validate()
        ...     if early_stop(val_f1):
        ...         break
    """
    
    def __init__(self, patience: int = 15, min_delta: float = 0.001):
        """
        Initialize early stopping monitor.
        
        Args:
            patience: Wait this many epochs for improvement
            min_delta: Minimum improvement magnitude
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, val_metric: float) -> bool:
        """
        Update early stopping state and return stop signal.
        
        Args:
            val_metric: Current validation metric (higher is better)
        
        Returns:
            bool: True if training should stop, False otherwise
        
        Usage:
            >>> if early_stopping(val_metric):
            ...     break  # Stop training
        """
        if self.best_score is None:
            # First call: initialize best score
            self.best_score = val_metric
        elif val_metric > self.best_score + self.min_delta:
            # Improvement: reset counter
            self.best_score = val_metric
            self.counter = 0
        else:
            # No improvement: increment counter
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


class ModelCheckpoint:
    """
    Model checkpointing callback: save best model during training.
    
    Saves a model checkpoint whenever the validation metric improves.
    Useful for recovering the best model after training, even if later
    epochs perform worse (overfitting).
    
    Args:
        save_dir (str): Directory to save checkpoints (will be created if needed)
        model_name (str): Name for the checkpoint files (e.g., "lstm_baseline")
    
    Attributes:
        best_score: Highest metric value seen so far
        save_dir: Output directory for checkpoints
        model_name: Prefix for checkpoint filenames
    
    Example:
        >>> checkpoint = ModelCheckpoint("results/checkpoints", "model_name")
        >>> for epoch in range(100):
        ...     val_f1 = validate()
        ...     checkpoint(model, val_f1, epoch)  # Saves if val_f1 improves
    """
    
    def __init__(self, save_dir: str, model_name: str):
        """
        Initialize model checkpointing.
        
        Args:
            save_dir: Directory for saving checkpoints
            model_name: Model identifier (used in filename)
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.best_score = None
    
    def __call__(self, model: torch.nn.Module, val_metric: float, epoch: int) -> None:
        """
        Save checkpoint if validation metric improves.
        
        Args:
            model: PyTorch model to checkpoint
            val_metric: Current validation metric (higher is better)
            epoch: Current epoch number
        
        Saves checkpoint to: {save_dir}/{model_name}_best.pt
        Checkpoint contains:
            - model.state_dict(): Model parameters
            - epoch: Epoch number when this checkpoint was saved
            - val_metric: Validation metric at checkpoint time
        """
        if self.best_score is None or val_metric > self.best_score:
            self.best_score = val_metric
            
            # Construct checkpoint path
            checkpoint_path = self.save_dir / f"{self.model_name}_best.pt"
            
            # Build checkpoint dict
            checkpoint = {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_metric": val_metric,
            }
            
            # Save checkpoint
            torch.save(checkpoint, checkpoint_path)
