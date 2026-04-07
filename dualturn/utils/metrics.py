"""
Evaluation metrics for turn-taking model.
"""

import torch
import numpy as np
from typing import Dict


def compute_shift_f1(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute F1, precision, recall for shift detection.

    Args:
        preds: [N, T, 2] float probabilities in [0, 1]
        targets: [N, T, 2] float labels (0 or 1 for hard, [0,1] for soft)
        threshold: Classification threshold (default: 0.5)

    Returns:
        Dictionary with averaged metrics: avg_precision, avg_recall, avg_f1
    """
    preds_binary = (preds > threshold).float()
    targets_binary = (targets > 0.5).float()

    metrics = {}
    for ch_idx, ch_name in enumerate(["ch0", "ch1"]):
        p = preds_binary[:, :, ch_idx].flatten()
        t = targets_binary[:, :, ch_idx].flatten()

        tp = (p * t).sum().item()
        fp = (p * (1 - t)).sum().item()
        fn = ((1 - p) * t).sum().item()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        metrics[f"{ch_name}_precision"] = precision
        metrics[f"{ch_name}_recall"] = recall
        metrics[f"{ch_name}_f1"] = f1

    metrics["avg_precision"] = (metrics["ch0_precision"] + metrics["ch1_precision"]) / 2
    metrics["avg_recall"] = (metrics["ch0_recall"] + metrics["ch1_recall"]) / 2
    metrics["avg_f1"] = (metrics["ch0_f1"] + metrics["ch1_f1"]) / 2

    return metrics


def compute_event_auc(preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """
    Compute AUC-ROC for event detection (threshold-free).

    Args:
        preds: [N, T, 2] float probabilities in [0, 1]
        targets: [N, T, 2] binary labels (0 or 1)

    Returns:
        Dictionary with avg_auc and per-channel auc values
    """
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return {"avg_auc": 0.5, "ch0_auc": 0.5, "ch1_auc": 0.5}

    metrics = {}
    aucs = []
    for ch_idx, ch_name in enumerate(["ch0", "ch1"]):
        p = preds[:, :, ch_idx].flatten().numpy()
        t = (targets[:, :, ch_idx].flatten() > 0.5).float().numpy()

        if t.sum() == 0 or t.sum() == len(t):
            metrics[f"{ch_name}_auc"] = 0.5
        else:
            try:
                metrics[f"{ch_name}_auc"] = float(roc_auc_score(t, p))
            except ValueError:
                metrics[f"{ch_name}_auc"] = 0.5
        aucs.append(metrics[f"{ch_name}_auc"])

    metrics["avg_auc"] = np.mean(aucs)
    return metrics


def compute_perplexity(loss: float) -> float:
    """
    Compute perplexity from cross-entropy loss.

    Perplexity = exp(loss)

    Used for Stage-1 (codebook prediction) as an interpretable metric.
    Lower perplexity = better next-codebook prediction.

    Args:
        loss: Cross-entropy loss value

    Returns:
        Perplexity value
    """
    return np.exp(loss)
