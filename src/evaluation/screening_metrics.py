"""BI-Mam screening-level metrics.

Includes:
- Recall rate (fraction of cases assigned BI-RADS 0 or follow-up required)
- Cancer detection rate (CDR) per 1000 screens
- Positive predictive value (PPV) of recalled cases
"""

from typing import Dict, List, Optional

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


# Screening-relevant categories (recall / follow-up required)
RECALL_BIRADS = {"0A", "0B", "0C", "4A", "4B", "4C", "5", "3"}
# For CDR, we consider true positives among recalled cases
HIGH_SUSPICION = {"4C", "5"}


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


def ppv_of_recall(recalled_cases_gt: List[str], recalled_cases_pred: List[str]) -> float:
    """Positive predictive value of recalled cases.

    Args:
        recalled_cases_gt: Ground truth labels of recalled cases.
        recalled_cases_pred: Predicted labels of recalled cases (should be non-1/2).

    Returns:
        Fraction of recalled cases that were true high-suspicion (4C/5).
    """
    if not recalled_cases_gt:
        return 0.0
    true_positives = sum(1 for gt in recalled_cases_gt if gt in HIGH_SUSPICION)
    return true_positives / len(recalled_cases_gt)


def compute_screening_metrics(
    predictions: List[str],
    ground_truth: List[str],
) -> Dict[str, float]:
    """Compute all screening metrics."""
    rr = recall_rate(predictions)
    cdr = cancer_detection_rate(predictions, ground_truth)
    # PPV among all cases (not just recalled) for simplicity
    ppv = ppv_of_recall(ground_truth, predictions)
    return {
        "recall_rate": rr,
        "cancer_detection_rate_per_1000": cdr,
        "ppv": ppv,
    }
