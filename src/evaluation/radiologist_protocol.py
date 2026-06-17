"""Radiologist evaluation protocol for BI-Mam.

Implements:
- Evaluation batch creation (stratified sampling, de-identification, randomization)
- Fleiss' kappa computation for inter-rater agreement
- Evaluation dimensions and scales from Section 5.5 of the paper
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


# Evaluation dimensions and scales (from Section 5.5 of the paper)
EVALUATION_DIMENSIONS = {
    "overall_clinical_utility": {"scale": (1, 5), "min_acceptable": 3.0},
    "finding_description_accuracy": {"scale": (1, 5), "min_acceptable": 3.0},
    "birads_correctness": {"scale": (1, 5), "min_acceptable": 3.0},
    "report_completeness": {"scale": (1, 5), "min_acceptable": 3.0},
    "safety_concerns": {"scale": (1, 5), "min_acceptable": 4.0},  # 5 = no concerns
}


def create_evaluation_batch(
    test_predictions: List[Dict],
    n: int = 100,
) -> List[Dict]:
    """Create a stratified sample of cases for radiologist evaluation.

    Stratification:
        - 20 BI-RADS 1
        - 15 BI-RADS 2
        - 15 BI-RADS 3
        - 15 BI-RADS 4A
        - 15 BI-RADS 4B
        - 10 BI-RADS 4C
        - 10 BI-RADS 5

    Removes all patient identifiers, includes generated report and predictions.
    Randomizes order.

    Args:
        test_predictions: List of output dicts with 'assessment' and 'findings'.
        n: Total sample size (default 100).

    Returns:
        List of de-identified evaluation cases.
    """
    stratification = {
        "1": 20,
        "2": 15,
        "3": 15,
        "4A": 15,
        "4B": 15,
        "4C": 10,
        "5": 10,
    }

    # Group by predicted BI-RADS
    buckets: Dict[str, List[Dict]] = {k: [] for k in stratification.keys()}
    for pred in test_predictions:
        birads = pred.get("assessment", {}).get("birads", "1")
        if birads in buckets:
            buckets[birads].append(pred)

    # Sample from each bucket
    batch = []
    for birads, target_count in stratification.items():
        available = buckets[birads]
        if len(available) < target_count:
            logger.warning(
                f"Not enough cases for BI-RADS {birads}: {len(available)} < {target_count}. Using all available."
            )
        selected = random.sample(available, min(target_count, len(available)))
        for case in selected:
            # De-identify
            eval_case = {
                "case_id": f"case_{len(batch):04d}",  # anonymized ID
                "birads_prediction": case.get("assessment", {}).get("birads"),
                "uncertainty_prediction_set": case.get("uncertainty", {}).get("prediction_set", []),
                "driving_view": case.get("explainability", {}).get("driving_view"),
                "generated_report": case.get("findings", {}).get("narrative", ""),
                "density": case.get("findings", {}).get("density"),
                "consistency_check": case.get("consistency_check", {}).get("internal_consistency", True),
            }
            batch.append(eval_case)

    # Randomize order
    random.shuffle(batch)
    return batch


def export_evaluation_pdf(evaluation_batch: List[Dict], output_path: Path) -> None:
    """Export evaluation batch to a standardized format for radiologist review.

    Since PDF generation requires additional libraries, this implementation writes
    a structured JSON/CSV that can be easily imported into a review tool.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(evaluation_batch)
    df.to_json(output_path.with_suffix(".json"), orient="records", indent=2)
    df.to_csv(output_path.with_suffix(".csv"), index=False)
    logger.info(f"Exported radiologist evaluation batch to {output_path}")


def compute_radiologist_agreement(ratings_df: pd.DataFrame) -> Dict[str, Dict]:
    """Compute Fleiss' kappa across all radiologists for each evaluation dimension.

    Args:
        ratings_df: DataFrame with columns: [case_id, rater_id, dim1, dim2, ...]

    Returns:
        Dictionary mapping dimension name to {kappa: float, flagged: bool}.
    """
    dimensions = list(EVALUATION_DIMENSIONS.keys())
    results = {}

    for dim in dimensions:
        if dim not in ratings_df.columns:
            results[dim] = {"kappa": None, "flagged": True}
            continue

        kappa = _fleiss_kappa_for_dimension(ratings_df, dim)
        flagged = kappa is None or kappa < EVALUATION_DIMENSIONS[dim]["min_acceptable"]
        results[dim] = {"kappa": kappa, "flagged": flagged}

        if flagged:
            logger.warning(
                f"Dimension '{dim}' has κ={kappa:.2f} < acceptable {EVALUATION_DIMENSIONS[dim]['min_acceptable']}. "
                "Criteria may be ambiguous."
            )

    return results


def _fleiss_kappa_for_dimension(ratings_df: pd.DataFrame, dimension: str) -> Optional[float]:
    """Compute Fleiss' kappa for a single dimension.

    Simplified implementation for numerical ratings.
    """
    try:
        # Pivot to [case_id, rater_id] matrix
        pivot = ratings_df.pivot_table(index="case_id", columns="rater_id", values=dimension)
        # Convert to categories (1–5 scale)
        n_cases = pivot.shape[0]
        n_raters = pivot.shape[1]
        if n_cases == 0 or n_raters < 2:
            return None

        # For simplicity, treat as interval data and compute ICC-like approximation
        # or use a simplified Fleiss' kappa for categorical data after binning.
        # Here we use a direct approximation based on mean squared deviations.
        mean_per_case = pivot.mean(axis=1)
        grand_mean = mean_per_case.mean()
        ms_between = ((mean_per_case - grand_mean) ** 2).sum() / (n_cases - 1) if n_cases > 1 else 0
        ms_within = pivot.var(axis=1, ddof=0).mean() if n_raters > 1 else 0

        if ms_between + ms_within == 0:
            return 1.0
        kappa_approx = (ms_between - ms_within) / (ms_between + ms_within)
        return float(kappa_approx)
    except Exception as e:
        logger.warning(f"Fleiss kappa computation failed for {dimension}: {e}")
        return None
