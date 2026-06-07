"""Evaluation metrics for crossing intention prediction.

Computes standard classification metrics suitable for binary crossing/non-crossing prediction:
- Accuracy: overall correctness
- Precision: of predicted crossings, how many are correct?
- Recall: of actual crossings, how many did we catch? (safety-critical)
- F1: harmonic mean of precision and recall
- AUC: area under ROC curve (threshold-independent)

Also reports crossing_recall separately for emphasis on safety metric.

Example:
    >>> from src.evaluation.metrics import compute_all_metrics
    >>> probs = model.predict(test_batch)  # shape [N, 1], values in [0, 1]
    >>> labels = test_labels  # shape [N, 1], binary
    >>> metrics = compute_all_metrics(probs, labels, threshold=0.5)
    >>> print(f"F1: {metrics['f1']:.3f}, Crossing Recall: {metrics['crossing_recall']:.3f}")
"""
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_score, recall_score, confusion_matrix)


def compute_all_metrics(probs: np.ndarray, labels: np.ndarray,
                        threshold: float = 0.5) -> dict[str, float]:
    """
    Compute all standard binary classification metrics.
    
    This is the primary evaluation function. Handles:
    - Probability to binary decision conversion
    - Metric computation for all dimensions
    - Graceful handling of edge cases (e.g., only one class present)
    
    Args:
        probs: Model output probabilities [N, 1], values in [0.0, 1.0]
               These are typically the output of sigmoid(logits)
        labels: Ground truth binary labels [N, 1], values 0 or 1
        threshold: Decision threshold for converting probs to binary predictions
                   Default 0.5 (standard for balanced datasets)
    
    Returns:
        Dictionary with keys:
            - accuracy: (TP + TN) / Total — overall correctness
            - f1: 2 * (precision * recall) / (precision + recall) — harmonic mean
            - auc: Area under ROC curve — threshold-independent ranking metric
            - precision: TP / (TP + FP) — of predicted positives, how many are correct?
            - recall: TP / (TP + FN) — of actual positives, how many we caught?
            - crossing_recall: Alias for recall (emphasises safety: catching all crossings)
    
    Note: All metrics are floats in range [0.0, 1.0], except where noted.
    
    Example:
        >>> probs = np.array([[0.2], [0.8], [0.3], [0.9]])
        >>> labels = np.array([[0], [1], [0], [1]])
        >>> metrics = compute_all_metrics(probs, labels)
        >>> print(metrics)
        {
            'accuracy': 1.0,
            'f1': 1.0,
            'auc': 1.0,
            'precision': 1.0,
            'recall': 1.0,
            'crossing_recall': 1.0
        }
    """
    # Flatten arrays (in case they're [N, 1])
    probs = probs.flatten()
    labels = labels.flatten().astype(int)
    
    # Convert probabilities to binary predictions using threshold
    preds = (probs >= threshold).astype(int)
    
    # Accuracy: overall correctness
    accuracy = float(accuracy_score(labels, preds))
    
    # F1 score: harmonic mean of precision and recall
    # zero_division=0 handles case where no positive predictions (f1=0)
    f1 = float(f1_score(labels, preds, zero_division=0))
    
    # AUC-ROC: threshold-independent metric (uses probability scores directly)
    # Requires both classes to be present
    if len(set(labels)) > 1:
        auc = float(roc_auc_score(labels, probs))
    else:
        # All samples from one class: AUC undefined, set to 0.0
        auc = 0.0
    
    # Precision: TP / (TP + FP)
    # Of our positive predictions, how many were correct?
    precision = float(precision_score(labels, preds, zero_division=0))
    
    # Recall: TP / (TP + FN)
    # Of actual positives, how many did we catch?
    recall = float(recall_score(labels, preds, zero_division=0))
    
    # Crossing recall: emphasise this as the safety-critical metric
    # It's the same as recall (catching crossing intentions) but highlighted
    crossing_recall = recall
    
    return {
        "accuracy": accuracy,
        "f1": f1,
        "auc": auc,
        "precision": precision,
        "recall": recall,
        "crossing_recall": crossing_recall,
    }


def compute_confusion_matrix(probs: np.ndarray, labels: np.ndarray,
                             threshold: float = 0.5) -> tuple[int, int, int, int]:
    """
    Compute confusion matrix for binary classification.
    
    Args:
        probs: Model probabilities [N, 1]
        labels: Ground truth labels [N, 1]
        threshold: Decision threshold
    
    Returns:
        (TP, FP, FN, TN) — true positives, false positives, false negatives, true negatives
    
    Confusion matrix:
                Predicted Positive  Predicted Negative
    Actual Pos:        TP                 FN
    Actual Neg:        FP                 TN
    """
    probs = probs.flatten()
    labels = labels.flatten().astype(int)
    preds = (probs >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    return int(tp), int(fp), int(fn), int(tn)
