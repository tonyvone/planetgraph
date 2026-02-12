"""Evaluation metrics for ranking and retrieval.

Metrics:
  - PR-AUC (Area Under Precision-Recall Curve)
  - ROC-AUC
  - Recall@K
  - NDCG@K
  - F1 Score
  - Log Loss
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    log_loss,
    precision_recall_curve,
)
from typing import Dict, Optional


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute standard ranking/classification metrics.

    Args:
        y_true: Binary ground truth labels (N,).
        y_score: Predicted scores/probabilities (N,).
        threshold: Decision threshold for binary predictions.

    Returns:
        Dict of metric name -> value.
    """
    metrics = {}

    # Handle edge cases
    if len(np.unique(y_true)) < 2:
        # Only one class present — AUC undefined
        metrics["pr_auc"] = 0.0
        metrics["roc_auc"] = 0.0
    else:
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))

    # Binary predictions
    y_pred = (y_score >= threshold).astype(int)
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    # Log loss (clamp predictions for numerical stability)
    y_prob = np.clip(y_score, 1e-7, 1 - 1e-7)
    metrics["log_loss"] = float(log_loss(y_true, y_prob, labels=[0, 1]))

    return metrics


def recall_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int = 20,
) -> float:
    """Compute Recall@K.

    Among the top-K scored items, what fraction of true positives are retrieved?

    Args:
        y_true: Binary relevance labels (N,).
        y_score: Predicted scores (N,).
        k: Number of top items to consider.

    Returns:
        Recall@K value.
    """
    n_pos = y_true.sum()
    if n_pos == 0:
        return 0.0
    top_k_idx = np.argsort(y_score)[::-1][:k]
    hits = y_true[top_k_idx].sum()
    return float(hits / n_pos)


def ndcg_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int = 10,
) -> float:
    """Compute NDCG@K (Normalized Discounted Cumulative Gain).

    Args:
        y_true: Relevance labels (can be binary or graded).
        y_score: Predicted scores (N,).
        k: Number of top items to consider.

    Returns:
        NDCG@K value.
    """
    # Predicted ranking
    order = np.argsort(y_score)[::-1][:k]
    gains = y_true[order]
    discounts = np.log2(np.arange(1, len(gains) + 1) + 1)
    dcg = (gains / discounts).sum()

    # Ideal ranking
    ideal_order = np.argsort(y_true)[::-1][:k]
    ideal_gains = y_true[ideal_order]
    ideal_dcg = (ideal_gains / discounts[:len(ideal_gains)]).sum()

    if ideal_dcg == 0:
        return 0.0
    return float(dcg / ideal_dcg)


def compute_retrieval_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ks: Optional[list] = None,
) -> Dict[str, float]:
    """Compute retrieval-specific metrics at multiple K values.

    Args:
        y_true: Binary relevance labels.
        y_score: Predicted scores.
        ks: List of K values to evaluate. Defaults to [5, 10, 20, 50].

    Returns:
        Dict of metric name -> value.
    """
    if ks is None:
        ks = [5, 10, 20, 50]

    metrics = {}
    for k in ks:
        metrics[f"recall@{k}"] = recall_at_k(y_true, y_score, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(y_true, y_score, k)

    return metrics
