#!/usr/bin/env python3
"""Generate radiologist evaluation batch and export for panel review.

Stratified sample: 100 cases across BI-RADS categories.
Cross-platform. Exports to CSV and JSON.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow direct execution

from src.evaluation.radiologist_protocol import create_evaluation_batch, export_evaluation_pdf
from src.utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate radiologist evaluation batch")
    parser.add_argument("--dataset", required=True, choices=["vindr_mammo", "dmid"], help="Dataset")
    parser.add_argument("--predictions", required=True, help="Path to evaluation predictions JSON")
    parser.add_argument("--n", type=int, default=100, help="Total sample size")
    parser.add_argument("--output-dir", default="data/radiologist_evaluation", help="Output directory")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        logger.error(f"Predictions file not found: {pred_path}")
        sys.exit(1)

    with open(pred_path) as f:
        data = json.load(f)
    
    test_predictions = data.get("outputs", [])
    if not test_predictions:
        logger.error("No predictions found in the file.")
        sys.exit(1)

    logger.info(f"Creating evaluation batch from {len(test_predictions)} predictions...")
    
    batch = create_evaluation_batch(test_predictions, n=args.n)
    logger.info(f"Selected {len(batch)} cases for radiologist review.")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    base_path = output_dir / f"radiologist_batch_{args.dataset}_{timestamp}"
    
    # Export to JSON and CSV
    export_evaluation_pdf(batch, base_path)
    
    logger.info(f"Radiologist evaluation batch exported to:")
    logger.info(f"  {base_path.with_suffix('.json')}")
    logger.info(f"  {base_path.with_suffix('.csv')}")


if __name__ == "__main__":
    setup_logging()
    sys.exit(main())
