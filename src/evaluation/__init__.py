"""BI-Mam evaluation framework.

Includes classification metrics, screening metrics, radiologist protocol,
and the evaluation runner with single-evaluation guarantee.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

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

    def _flag_path(self, model_name: str, dataset_name: str, split: str = "test", version: Optional[int] = None) -> Path:
        if version is not None:
            return self.data_dir / f"evaluated_v{version}_{dataset_name}_{model_name}_{split}.flag"
        return self.data_dir / f"evaluated_{dataset_name}_{model_name}_{split}.flag"

    def _get_next_version(self, model_name: str, dataset_name: str, split: str = "test") -> int:
        """Get the next version number for versioned flag files."""
        version = 1
        while self._flag_path(model_name, dataset_name, split, version).exists():
            version += 1
        return version

    def run_evaluation(
        self,
        model_name: str,
        dataset_name: str,
        split: str = "test",
        allow_re_evaluate: bool = False,
        changelog: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run evaluation on a dataset split, enforcing the single-evaluation guarantee.

        Supports versioned flag files for bug-fix re-evaluation with documented justification.

        Args:
            model_name: Key from models.yaml (e.g., 'medgemma_4b').
            dataset_name: Dataset name (e.g., 'vindr_mammo').
            split: Which split to evaluate (default 'test').
            allow_re_evaluate: If True, creates a new versioned flag instead of raising.
                Requires `changelog` to document the reason.
            changelog: Required if allow_re_evaluate=True. Documents what changed and why.

        Returns:
            Dictionary with all evaluation metrics and per-case results.

        Raises:
            RuntimeError: If the test set has already been evaluated and allow_re_evaluate is False.
        """
        flag = self._flag_path(model_name, dataset_name, split)
        if flag.exists() and not allow_re_evaluate:
            raise RuntimeError(
                f"Test set has already been evaluated for {model_name} on {dataset_name}. "
                f"Re-evaluation would compromise the single-evaluation guarantee. "
                f"Delete {flag} only if you have a documented methodological reason, or "
                f"use allow_re_evaluate=True with a changelog to create a versioned flag."
            )

        if flag.exists() and allow_re_evaluate:
            if not changelog:
                raise ValueError("changelog is required when allow_re_evaluate=True")
            version = self._get_next_version(model_name, dataset_name, split)
            flag = self._flag_path(model_name, dataset_name, split, version)
            logger.info(f"Re-evaluation allowed. Creating versioned flag: {flag}")
            logger.info(f"Changelog: {changelog}")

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

        # Load ground truth labels if available
        gt_path = self.data_dir / "processed" / dataset_name / "labels.json"
        ground_truth = {}
        if gt_path.exists():
            with open(gt_path) as f:
                ground_truth = json.load(f)
        else:
            logger.warning(f"Ground truth labels not found: {gt_path}. Metrics requiring ground truth will be unavailable.")

        # Run pipeline on all test cases
        outputs = []
        y_true = []
        y_pred = []
        y_prob = []
        for pid in patient_ids:
            try:
                output = pipeline.process_study(patient_id=pid)
                outputs.append(output.model_dump(mode="json"))

                # Collect predictions and ground truth for metrics
                pred_birads = output.assessment.birads
                y_pred.append(pred_birads)

                if pid in ground_truth:
                    true_birads = ground_truth[pid].get("birads", "1")
                    y_true.append(true_birads)
                    probs = output.uncertainty.class_probabilities
                    if probs is not None:
                        prob_array = [probs.get(str(i), 0.0) for i in range(10)]
                        y_prob.append(prob_array)

            except Exception as e:
                logger.error(f"Failed to process {pid}: {e}")
                outputs.append({"patient_id": pid, "error": str(e)})

        # Compute metrics if ground truth is available
        metrics = {
            "n_cases_evaluated": len(outputs),
            "model_name": model_name,
            "dataset_name": dataset_name,
            "split": split,
        }

        if len(y_true) > 0 and len(y_pred) == len(y_true):
            try:
                metrics["quadratic_weighted_kappa"] = quadratic_weighted_kappa(y_true, y_pred)
            except Exception as e:
                logger.warning(f"QWK computation failed: {e}")

            try:
                metrics["under_triage_rate"] = under_triage_rate(y_true, y_pred)
            except Exception as e:
                logger.warning(f"Under-triage computation failed: {e}")

            try:
                if y_prob:
                    y_prob_array = np.array(y_prob)
                    metrics["expected_calibration_error"] = expected_calibration_error(y_true, y_prob_array)
            except Exception as e:
                logger.warning(f"ECE computation failed: {e}")

            try:
                screening = compute_screening_metrics(y_pred, y_true)
                metrics.update(screening)
            except Exception as e:
                logger.warning(f"Screening metrics failed: {e}")

        # Log all metrics to MLflow
        try:
            import mlflow
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value)
        except Exception:
            pass

        # Save per-case results
        results_path = self.data_dir / "evaluation" / f"{dataset_name}_{model_name}_{split}_results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump({"metrics": metrics, "outputs": outputs}, f, indent=2)

        # Write flag file with version and changelog metadata
        flag_content = f"Evaluated: {json.dumps(metrics, indent=2)}\n"
        if changelog:
            flag_content += f"Changelog: {changelog}\n"
        flag_content += f"Timestamp: {__import__('datetime').datetime.now().isoformat()}\n"
        flag.write_text(flag_content)
        logger.info(f"Evaluation complete. Flag written to {flag}")

        end_run()
        return {"metrics": metrics, "outputs": outputs}

    def run_challenge_evaluation(
        self,
        model_name: str,
        dataset_name: str,
        split: str = "challenge",
    ) -> Dict[str, Any]:
        """Run evaluation on the challenge set (no single-evaluation guarantee).

        The challenge set is a held-out subset of training data for iterative
        development. Unlike the test set, it can be evaluated multiple times
        without compromising statistical validity.

        Args:
            model_name: Key from models.yaml.
            dataset_name: Dataset name.
            split: Which split to evaluate (default 'challenge').

        Returns:
            Dictionary with all evaluation metrics and per-case results.
        """
        start_run(run_name=f"challenge_{model_name}_{dataset_name}", experiment_name="bimam")

        split_file = self.data_dir / "splits" / f"{dataset_name}_splits.json"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        with open(split_file) as f:
            splits = json.load(f)
        patient_ids = splits.get(split, [])
        if not patient_ids:
            logger.warning(f"No patients found in challenge split for {dataset_name}")
            end_run()
            return {"metrics": {}, "outputs": [], "n_cases": 0}

        logger.info(f"Evaluating {model_name} on {dataset_name} challenge: {len(patient_ids)} patients")

        pipeline = BIMamPipeline(model_name=model_name, dataset_name=dataset_name)

        gt_path = self.data_dir / "processed" / dataset_name / "labels.json"
        ground_truth = {}
        if gt_path.exists():
            with open(gt_path) as f:
                ground_truth = json.load(f)

        outputs = []
        y_true = []
        y_pred = []
        y_prob = []
        for pid in patient_ids:
            try:
                output = pipeline.process_study(patient_id=pid)
                outputs.append(output.model_dump(mode="json"))
                pred_birads = output.assessment.birads
                y_pred.append(pred_birads)
                if pid in ground_truth:
                    true_birads = ground_truth[pid].get("birads", "1")
                    y_true.append(true_birads)
                    probs = output.uncertainty.class_probabilities
                    if probs is not None:
                        prob_array = [probs.get(str(i), 0.0) for i in range(10)]
                        y_prob.append(prob_array)
            except Exception as e:
                logger.error(f"Failed to process challenge case {pid}: {e}")
                outputs.append({"patient_id": pid, "error": str(e)})

        metrics = {
            "n_cases_evaluated": len(outputs),
            "model_name": model_name,
            "dataset_name": dataset_name,
            "split": split,
        }

        if len(y_true) > 0 and len(y_pred) == len(y_true):
            try:
                metrics["quadratic_weighted_kappa"] = quadratic_weighted_kappa(y_true, y_pred)
            except Exception as e:
                logger.warning(f"QWK computation failed: {e}")
            try:
                metrics["under_triage_rate"] = under_triage_rate(y_true, y_pred)
            except Exception as e:
                logger.warning(f"Under-triage computation failed: {e}")
            try:
                if y_prob:
                    y_prob_array = np.array(y_prob)
                    metrics["expected_calibration_error"] = expected_calibration_error(y_true, y_prob_array)
            except Exception as e:
                logger.warning(f"ECE computation failed: {e}")
            try:
                screening = compute_screening_metrics(y_pred, y_true)
                metrics.update(screening)
            except Exception as e:
                logger.warning(f"Screening metrics failed: {e}")

        try:
            import mlflow
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value)
        except Exception:
            pass

        results_path = self.data_dir / "evaluation" / f"{dataset_name}_{model_name}_{split}_results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump({"metrics": metrics, "outputs": outputs}, f, indent=2)

        logger.info(f"Challenge evaluation complete. Results saved to {results_path}")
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
