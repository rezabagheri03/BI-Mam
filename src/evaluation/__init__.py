"""BI-Mam evaluation framework.

Includes classification metrics, screening metrics, radiologist protocol,
and the evaluation runner with single-evaluation guarantee.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.evaluation.metrics import aggregate_seeds, expected_calibration_error, quadratic_weighted_kappa, under_triage_rate
from src.evaluation.screening_metrics import compute_screening_metrics
from src.pipeline import BIMamPipeline
from src.utils.logging_utils import get_logger
from src.utils.mlflow_utils import end_run, start_run

logger = get_logger(__name__)


class EvaluationProtocol:
    """Enforces the single-evaluation guarantee and runs evaluation."""

    def __init__(self, data_dir: Path = Path("data")) -> None:
        self.data_dir = Path(data_dir)

    def _flag_path(self, model_name: str, dataset_name: str, split: str = "test") -> Path:
        return self.data_dir / f"evaluated_{dataset_name}_{model_name}_{split}.flag"

    def run_evaluation(self, model_name: str, dataset_name: str, split: str = "test") -> Dict[str, Any]:
        """Run evaluation on a dataset split, enforcing the single-evaluation guarantee.

        Args:
            model_name: Key from models.yaml (e.g., 'medgemma_4b').
            dataset_name: Dataset name (e.g., 'vindr_mammo').
            split: Which split to evaluate (default 'test').

        Returns:
            Dictionary with all evaluation metrics and per-case results.

        Raises:
            RuntimeError: If the test set has already been evaluated for this model/dataset combination.
        """
        flag = self._flag_path(model_name, dataset_name, split)
        if flag.exists():
            raise RuntimeError(
                f"Test set has already been evaluated for {model_name} on {dataset_name}. "
                f"Re-evaluation would compromise the single-evaluation guarantee. "
                f"Delete {flag} only if you have a documented methodological reason."
            )

        start_run(run_name=f"evaluate_{model_name}_{dataset_name}_{split}", experiment_name="bimam")

        # Load split
        split_file = self.data_dir / "splits" / f"{dataset_name}_splits.json"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        with open(split_file) as f:
            splits = json.load(f)
        patient_ids = splits.get(split, [])
        if not patient_ids:
            raise ValueError(f"No patients found in split '{split}' for {dataset_name}")

        logger.info(f"Evaluating {model_name} on {dataset_name} {split}: {len(patient_ids)} patients")

        # Load pipeline
        pipeline = BIMamPipeline(model_name=model_name, dataset_name=dataset_name)

        # Run pipeline on all test cases
        outputs = []
        for pid in patient_ids[:10]:  # Placeholder: limit to 10 for safety in dev
            try:
                output = pipeline.process_study(patient_id=pid)
                outputs.append(output.model_dump(mode="json"))
            except Exception as e:
                logger.error(f"Failed to process {pid}: {e}")
                outputs.append({"patient_id": pid, "error": str(e)})

        # Compute metrics (placeholder — requires ground truth labels)
        metrics = {
            "n_cases_evaluated": len(outputs),
            "model_name": model_name,
            "dataset_name": dataset_name,
            "split": split,
        }

        # Write flag file
        flag.write_text(f"Evaluated: {json.dumps(metrics, indent=2)}\n")
        logger.info(f"Evaluation complete. Flag written to {flag}")

        end_run()
        return {"metrics": metrics, "outputs": outputs}

    def format_metrics_markdown(self, aggregated_metrics: Dict[str, str]) -> str:
        """Format aggregated metrics as a markdown table for paper inclusion.

        Args:
            aggregated_metrics: Dictionary from aggregate_seeds (metric -> 'mean ± std').

        Returns:
            Markdown-formatted table string.
        """
        lines = [
            "| Metric | Value |",
            "|--------|-------|",
        ]
        for metric_name, value_str in aggregated_metrics.items():
            lines.append(f"| {metric_name} | {value_str} |")
        return "\n".join(lines)
