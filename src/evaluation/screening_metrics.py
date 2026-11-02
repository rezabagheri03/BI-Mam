"""BI-Mam screening-level metrics.

Includes:
- Recall rate (fraction of cases assigned BI-RADS 0 or follow-up required)
- Cancer detection rate (CDR) per 1000 screens
- Positive predictive value (PPV) of recalled cases
- Prevalence-corrected metrics for screening populations (Solution #2B)
- Decision curve analysis (Solution #2B)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


# Screening-relevant categories (recall / follow-up required)
RECALL_BIRADS = {"0A", "0B", "0C", "4A", "4B", "4C", "5", "3"}
# For CDR, we consider true positives among recalled cases
HIGH_SUSPICION = {"4C", "5"}

# Typical screening population cancer prevalence (per 1000 screens)
# Source: ACR BI-RADS Atlas, typical screening program rates
DEFAULT_SCREENING_PREVALENCE = 5.0  # 5 cancers per 1000 screens


def recall_rate(predictions: List[str], threshold_birads: str = "0") -> float:
    """Fraction of cases assigned BI-RADS 0 or follow-up required.

    Default threshold includes any non-BI-RADS 1/2 category as recall.
    More precisely: 0, 0A, 0B, 0C, 3, 4A, 4B, 4C, 5.
    """
    recalled = sum(1 for p in predictions if p not in {"1", "2"})
    return recalled / len(predictions) if predictions else 0.0


def cancer_detection_rate(
    predictions: List[str],
    ground_truth: List[str],
    per_n: int = 1000,
) -> float:
    """Cancers detected per `per_n` screens.

    A "cancer detected" is defined as a true high-suspicion (4C/5) case that was correctly
    recalled (i.e., predicted as anything other than 1 or 2, which would miss it).
    In screening context, any recall that leads to biopsy and diagnosis of cancer counts.

    Simplification: count true 4C/5 cases where prediction is not 1 or 2.
    """
    if not predictions or not ground_truth:
        return 0.0

    detected = sum(
        1 for gt, pred in zip(ground_truth, predictions)
        if gt in HIGH_SUSPICION and pred not in {"1", "2"}
    )
    total_screens = len(ground_truth)
    return (detected / total_screens) * per_n if total_screens > 0 else 0.0


def ppv_of_recall(predictions: List[str], ground_truth: List[str]) -> float:
    """Positive predictive value of recalled cases.

    PPV = fraction of recalled cases that were true high-suspicion (4C/5).
    Computed among recalled cases only, not all cases.

    Args:
        predictions: Predicted BI-RADS labels for all cases.
        ground_truth: True BI-RADS labels for all cases.

    Returns:
        PPV among recalled cases. Returns 0.0 if no cases were recalled.
    """
    if not predictions or not ground_truth:
        return 0.0

    # Filter to recalled cases only (predicted as non-1/2)
    recalled_gt = [
        gt for gt, pred in zip(ground_truth, predictions)
        if pred not in {"1", "2"}
    ]
    if not recalled_gt:
        return 0.0
    true_positives = sum(1 for gt in recalled_gt if gt in HIGH_SUSPICION)
    return true_positives / len(recalled_gt)


def compute_screening_metrics(
    predictions: List[str],
    ground_truth: List[str],
    screening_prevalence: float = DEFAULT_SCREENING_PREVALENCE,
) -> Dict[str, float]:
    """Compute all screening metrics with prevalence correction."""
    rr = recall_rate(predictions)
    cdr = cancer_detection_rate(predictions, ground_truth)
    # PPV computed among recalled cases only (fixed per technical doc)
    ppv = ppv_of_recall(predictions, ground_truth)

    # Prevalence-corrected CDR (Solution #2B)
    # Adjusts the observed CDR to what would be expected in a true screening population
    obs_prevalence = sum(1 for gt in ground_truth if gt in HIGH_SUSPICION) / max(len(ground_truth), 1)
    if obs_prevalence > 0:
        correction_factor = (screening_prevalence / 1000) / obs_prevalence
        corrected_cdr = cdr * correction_factor
    else:
        corrected_cdr = 0.0

    return {
        "recall_rate": rr,
        "cancer_detection_rate_per_1000": cdr,
        "ppv": ppv,
        "screening_prevalence_used": screening_prevalence,
        "cancer_detection_rate_per_1000_prevalence_corrected": corrected_cdr,
        "dataset_cancer_prevalence": obs_prevalence,
    }


def decision_curve_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Decision curve analysis for net benefit across threshold probabilities (Solution #2B).

    Computes net benefit = (TP / N) - (FP / N) * (pt / (1 - pt))
    where pt is the threshold probability.

    This shows the clinical utility of the model across different decision thresholds,
    accounting for the harm-benefit tradeoff of false positives vs. false negatives.

    Args:
        y_true: Binary ground truth array (1 = cancer, 0 = no cancer).
        y_prob: Predicted probability of cancer (high suspicion).
        thresholds: Array of threshold probabilities to evaluate.
            Defaults to 0.01 to 0.99 in 0.01 steps.

    Returns:
        Dictionary with:
            - thresholds: array of threshold probabilities
            - net_benefit_model: net benefit of using the model at each threshold
            - net_benefit_treat_all: net benefit of treating all patients
            - net_benefit_treat_none: net benefit of treating no patients (always 0)
    """
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)

    n = len(y_true)
    total_pos = y_true.sum()
    total_neg = n - total_pos

    net_benefit_model = np.zeros_like(thresholds)
    net_benefit_treat_all = np.zeros_like(thresholds)

    for i, pt in enumerate(thresholds):
        # Model strategy: predict positive if prob >= pt
        predicted_positive = (y_prob >= pt).astype(int)
        tp = np.sum((predicted_positive == 1) & (y_true == 1))
        fp = np.sum((predicted_positive == 1) & (y_true == 0))

        if n > 0:
            net_benefit_model[i] = (tp / n) - (fp / n) * (pt / (1 - pt))
        else:
            net_benefit_model[i] = 0.0

        # Treat-all strategy
        if total_pos > 0 and n > 0:
            net_benefit_treat_all[i] = (total_pos / n) - (total_neg / n) * (pt / (1 - pt))
        else:
            net_benefit_treat_all[i] = 0.0

    return {
        "thresholds": thresholds,
        "net_benefit_model": net_benefit_model,
        "net_benefit_treat_all": net_benefit_treat_all,
        "net_benefit_treat_none": np.zeros_like(thresholds),
    }
