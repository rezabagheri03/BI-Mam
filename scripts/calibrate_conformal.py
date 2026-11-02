#!/usr/bin/env python3
"""Calibrate conformal predictor on validation set.

Cross-platform, dataset-specific per INV-6.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow direct execution

from src.stage5.conformal_predictor import ClassConditionalConformal
from src.utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Calibrate conformal predictor for BI-Mam")
    parser.add_argument("--dataset", required=True, choices=["vindr_mammo", "dmid"], help="Dataset to calibrate on")
    parser.add_argument("--val-predictions", default=None, help="Path to .npz with val_probs and val_labels")
    parser.add_argument("--alpha", type=float, default=0.10, help="Conformal alpha")
    parser.add_argument("--coverage-target", type=float, default=0.90, help="Coverage target")
    args = parser.parse_args()

    # Default path: data/evaluation/{dataset}_val_predictions.npz
    val_file = Path(args.val_predictions) if args.val_predictions else Path(f"data/evaluation/{args.dataset}_val_predictions.npz")
    
    if not val_file.exists():
        logger.error(f"Validation predictions not found: {val_file}")
        logger.error("Run evaluation on validation set first, or provide --val-predictions.")
        sys.exit(1)

    logger.info(f"Loading validation predictions from {val_file}")
    val_data = np.load(val_file)
    val_probs = val_data["probs"]
    val_labels = val_data["labels"]

    logger.info(f"Calibrating on {len(val_labels)} validation samples, alpha={args.alpha}, target={args.coverage_target}")
    
    cp = ClassConditionalConformal(
        alpha=args.alpha,
        coverage_target=args.coverage_target,
    )
    cp.calibrate(val_probs, val_labels, dataset_name=args.dataset)
    
    # Validate coverage on validation set
    coverage = cp.validate_coverage(val_probs, val_labels, dataset_name=args.dataset)
    logger.info(f"Overall coverage: {coverage.get('overall_coverage', 'N/A'):.4f}")
    logger.info(f"Flagged classes: {coverage.get('flagged_classes', [])}")
    
    # Save calibration
    cal_path = Path(f"data/splits/{args.dataset}_conformal.json")
    cp.save(cal_path)
    logger.info(f"Calibration saved to {cal_path}")
    
    return 0


if __name__ == "__main__":
    setup_logging()
    sys.exit(main())
