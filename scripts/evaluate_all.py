#!/usr/bin/env python3
"""Run full evaluation on test set for all models and datasets.

Enforces single-evaluation guarantee (flag file mechanism).
Cross-platform, 12GB VRAM safe.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow direct execution

from src.evaluation import EvaluationProtocol
from src.utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate BI-Mam models")
    parser.add_argument("--dataset", required=True, choices=["vindr_mammo", "dmid", "all"], help="Dataset to evaluate")
    parser.add_argument("--models", nargs="+", default=None, help="Models to evaluate (default: all)")
    parser.add_argument("--split", default="test", choices=["test", "validation"], help="Split to evaluate")
    parser.add_argument("--force", action="store_true", help="Force re-evaluation (deletes flag files)")
    args = parser.parse_args()

    datasets = ["vindr_mammo", "dmid"] if args.dataset == "all" else [args.dataset]
    model_names = args.models or ["medgemma_4b", "llava_med_7b", "qwen25_vl_7b"]

    if args.force:
        logger.warning("--force specified: deleting existing flag files to allow re-evaluation.")
        for dataset in datasets:
            for model in model_names:
                flag = Path(f"data/evaluated_{dataset}_{model}_{args.split}.flag")
                if flag.exists():
                    logger.info(f"Deleting {flag}")
                    flag.unlink()

    protocol = EvaluationProtocol(data_dir=Path("data"))
    all_results = {}

    for dataset_name in datasets:
        for model_name in model_names:
            logger.info(f"=== Evaluating {model_name} on {dataset_name} {args.split} ===")
            try:
                results = protocol.run_evaluation(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    split=args.split,
                )
                all_results[f"{model_name}_{dataset_name}"] = results
                logger.info(f"Evaluation complete: {results.get('metrics', {})}")
            except RuntimeError as e:
                if "already been evaluated" in str(e):
                    logger.warning(f"Skipping {model_name} on {dataset_name}: {e}")
                else:
                    logger.error(f"Evaluation failed: {e}")
            except Exception as e:
                logger.error(f"Unexpected error during evaluation: {e}", exc_info=True)

    logger.info("All evaluation runs complete.")
    return 0


if __name__ == "__main__":
    setup_logging()
    sys.exit(main())
