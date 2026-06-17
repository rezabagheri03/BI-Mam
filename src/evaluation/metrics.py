"""BI-Mam classification and evaluation metrics.

Includes:
- Quadratic weighted kappa (BI-RADS 10-class)
- Under-triage rate (4C/5 cases classified as ≤3 or lower)
- Sensitivity at target specificity
- AUPRC (high-suspicion binary)
- Expected Calibration Error (ECE)
- Brier score (high-suspicion binary)
- Reliability diagram generation
- Multi-seed aggregation

Prohibited: Raw accuracy on imbalanced binary tasks as primary metric.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


BI_RADS_INDEX = {"0A": 0, "0B": 1, "0C": 2, "1": 3, "2": 4, "3": 5, "4A": 6, "4B": 7, "4C": 8, "5": 9}


def _to_index(labels: List[str]) -> np.ndarray:
    return np.array([BI_RADS_INDEX.get(str(l).upper(), 3) for l in labels])


def _assert_accuracy_not_sole_metric(y_true: List[int], requested_metrics: List[str]) -> None:
    """Enforce INV-3: raw accuracy must not be sole metric on imbalanced tasks."""
    if "accuracy" not in requested_metrics:
        return
    y_arr = np.array(y_true)
    positive_prevalence = y_arr.mean() if y_arr.dtype == bool or np.issubdtype(y_arr.dtype, np.integer) else None
    if positive_prevalence is not None and positive_prevalence < 0.20 and requested_metrics == ["accuracy"]:
        raise ValueError(
            "INV-3 violation: Positive class prevalence is < 20%. "
            "Raw accuracy must not be reported as the sole primary metric for imbalanced binary tasks. "
            "Use AUPRC or another clinically appropriate metric instead."
        )



def quadratic_weighted_kappa(y_true: List[str], y_pred: List[str], n_classes: int = 10) -> float:
    """Compute quadratic weighted kappa on BI-RADS labels."""
    y_t = _to_index(y_true)
    y_p = _to_index(y_pred)
    return cohen_kappa_score(y_t, y_p, weights="quadratic")


def under_triage_rate(y_true: List[str], y_pred: List[str]) -> float:
    """Fraction of true BI-RADS 4C/5 cases assigned as ≤3 or 4B (lower than 4C).

    Specifically: true 4C/5 predicted as {0A, 0B, 0C, 1, 2, 3, 4A, 4B}.
    """
    high_suspicion = {"4C", "5"}
    under_triage_classes = {"0A", "0B", "0C", "1", "2", "3", "4A", "4B"}
    total = sum(1 for t in y_true if t in high_suspicion)
    under = sum(1 for t, p in zip(y_true, y_pred) if t in high_suspicion and p in under_triage_classes)
    return under / total if total > 0 else 0.0


def sensitivity_at_specificity(
    y_true: List[str],
    y_scores: List[float],
    target_specificity: float = 0.90,
) -> Optional[float]:
    """Compute sensitivity at a target specificity for high-suspicion binary task.

    Args:
        y_true: True BI-RADS labels.
        y_scores: Predicted probability of high-suspicion (4C/5) class.
        target_specificity: Target specificity value (default 0.90).

    Returns:
        Sensitivity at the target specificity, or None if not computable.
    """
    y_binary = np.array([1 if t in {"4C", "5"} else 0 for t in y_true])
    if len(set(y_binary)) < 2:
        return None
    fpr, tpr, thresholds = roc_curve(y_binary, y_scores)
    specificity = 1 - fpr
    # specificity is non-increasing; the valid indices form a prefix [0..k].
    # We want the LAST valid index (highest sensitivity at required specificity).
    valid_indices = np.where(specificity >= target_specificity)[0]
    if len(valid_indices) == 0:
        return None
    idx = valid_indices[-1]
    return float(tpr[idx])


def auprc(y_true: List[str], y_scores: List[float]) -> Optional[float]:
    """Area under precision-recall curve for high-suspicion binary task."""
    y_binary = np.array([1 if t in {"4C", "5"} else 0 for t in y_true])
    if len(set(y_binary)) < 2:
        return None
    precision, recall, _ = precision_recall_curve(y_binary, y_scores)
    return float(np.trapz(precision, recall))


def expected_calibration_error(
    y_true: List[str],
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width bins.

    Args:
        y_true: True BI-RADS labels.
        y_prob: Predicted probabilities [n_samples, n_classes] (softmax).
        n_bins: Number of bins for ECE.

    Returns:
        ECE value (float).
    """
    y_true_idx = _to_index(y_true)
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    accuracies = (predictions == y_true_idx).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if in_bin.sum() > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += in_bin.sum() * np.abs(avg_confidence - avg_accuracy)

    ece /= len(y_true) if len(y_true) > 0 else 1.0
    return float(ece)


def brier_score(y_true: List[str], y_prob: np.ndarray) -> float:
    """Brier score for the high-suspicion binary task (4C/5 vs rest).

    Args:
        y_true: True BI-RADS labels.
        y_prob: Predicted probabilities [n_samples, n_classes].

    Returns:
        Brier score (float).
    """
    y_binary = np.array([1 if t in {"4C", "5"} else 0 for t in y_true])
    # High-suspicion probability is sum of 4C and 5 class probabilities
    idx_4c = BI_RADS_INDEX["4C"]
    idx_5 = BI_RADS_INDEX["5"]
    y_prob_positive = y_prob[:, idx_4c] + y_prob[:, idx_5]
    return brier_score_loss(y_binary, y_prob_positive)


def reliability_diagram(
    y_true: List[str],
    y_prob: np.ndarray,
    n_bins: int = 10,
    save_path: Optional[Path] = None,
) -> None:
    """Generate and save a reliability diagram."""
    y_true_idx = _to_index(y_true)
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    accuracies = (predictions == y_true_idx).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_accuracies = []
    bin_counts = []

    for i in range(n_bins):
        in_bin = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if in_bin.sum() > 0:
            bin_accuracies.append(accuracies[in_bin].mean())
            bin_counts.append(in_bin.sum())
        else:
            bin_accuracies.append(0.0)
            bin_counts.append(0)

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--")
    plt.bar(bin_centers, bin_accuracies, width=0.08, alpha=0.6, edgecolor="black")
    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved reliability diagram to {save_path}")
    plt.close()


def aggregate_seeds(results_list: List[Dict[str, float]]) -> Dict[str, str]:
    """Aggregate metrics across multiple seeds.

    Returns:
        Dictionary mapping metric name to "mean ± std" string.
    """
    if not results_list:
        return {}
    keys = list(results_list[0].keys())
    aggregated = {}
    for key in keys:
        values = [r[key] for r in results_list if key in r and r[key] is not None]
        if not values:
            aggregated[key] = "N/A"
        else:
            mean = np.mean(values)
            std = np.std(values)
            aggregated[key] = f"{mean:.4f} ± {std:.4f}"
    return aggregated
