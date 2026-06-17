"""Stage 5: Class-Conditional Conformal Predictor.

Implements conformal prediction with per-class thresholds,
BI-RADS 5 safety rule, and dataset-specific calibration isolation.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ClassConditionalConformal:
    """Class-conditional conformal predictor for BI-RADS classification.

    Calibration thresholds are stored separately per dataset to enforce INV-6.
    """

    alpha: float = 0.10
    coverage_target: float = 0.90
    min_calibration_samples: int = 200
    birads5_safety_threshold: float = 0.10

    # Calibration state
    thresholds: Dict[str, Optional[float]] = field(default_factory=dict)
    reliable_classes: List[str] = field(default_factory=list)
    calibration_dataset: Optional[str] = None

    def calibrate(
        self,
        cal_softmax_probs: np.ndarray,
        cal_labels: np.ndarray,
        dataset_name: str,
    ) -> None:
        """Calibrate conformal predictor on a validation set.

        Args:
            cal_softmax_probs: Array of shape [n_samples, 10] with class probabilities.
            cal_labels: Array of shape [n_samples] with integer class indices 0–9.
            dataset_name: Name of the dataset (e.g., 'vindr_mammo'). Stored to enforce isolation.
        """
        self.calibration_dataset = dataset_name
        self.thresholds = {}
        self.reliable_classes = []

        class_names = ["0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"]

        for class_idx, class_name in enumerate(class_names):
            mask = cal_labels == class_idx
            count = int(mask.sum())

            if count < self.min_calibration_samples:
                logger.warning(
                    f"Class {class_name} has only {count} calibration samples "
                    f"(< {self.min_calibration_samples}). Using safety rule instead of conformal threshold."
                )
                self.thresholds[class_name] = None
                continue

            # Nonconformity scores: 1 - p(true_class)
            class_probs = cal_softmax_probs[mask, class_idx]
            scores = 1.0 - class_probs
            n = len(scores)
            # Quantile at level ceil((n+1)*(1-alpha))/n
            quantile_level = np.ceil((n + 1) * (1 - self.alpha)) / n
            quantile_level = min(quantile_level, 1.0)
            threshold = float(np.quantile(scores, quantile_level, method="higher"))
            self.thresholds[class_name] = threshold
            self.reliable_classes.append(class_name)

            logger.info(
                f"Calibrated class {class_name}: n={count}, threshold={threshold:.4f}"
            )

        # Explicit note on BI-RADS 5
        if "5" in self.reliable_classes:
            logger.warning(
                "BI-RADS 5 calibration is unreliable even with sufficient samples due to class rarity. "
                "Safety rule will always be applied in parallel."
            )

    def predict_set(self, softmax_probs: np.ndarray, dataset_name: str) -> Dict:
        """Predict conformal prediction set for a single sample.

        Args:
            softmax_probs: Array of shape [10] with class probabilities.
            dataset_name: Must match calibration dataset (INV-6).

        Returns:
            Dictionary with:
                - prediction_set: list of BI-RADS classes in the set
                - routing_decision: one of the routing decisions
                - birads_5_safety_triggered: bool
                - conformal_classes: list of classes that passed conformal threshold
                - safety_classes: list of classes that passed safety rule
        """
        assert self.calibration_dataset == dataset_name, (
            f"Calibration dataset mismatch: calibrated on {self.calibration_dataset}, "
            f"but prediction requested for {dataset_name}. This violates INV-6."
        )

        class_names = ["0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"]
        prediction_set = []
        conformal_classes = []
        safety_classes = []
        birads_5_safety_triggered = False

        # BI-RADS 5 safety rule (INV-9)
        if softmax_probs[9] > self.birads5_safety_threshold:
            prediction_set.append("5")
            safety_classes.append("5")
            birads_5_safety_triggered = True

        for class_idx, class_name in enumerate(class_names):
            prob = softmax_probs[class_idx]

            if class_name in self.reliable_classes and self.thresholds[class_name] is not None:
                # Conformal inclusion: include if (1 - p(class)) <= threshold
                score = 1.0 - prob
                if score <= self.thresholds[class_name]:
                    if class_name not in prediction_set:
                        prediction_set.append(class_name)
                    conformal_classes.append(class_name)
            else:
                # Unreliable class: safety rule (include if prob > 0.1)
                if prob > 0.1 and class_name not in prediction_set:
                    prediction_set.append(class_name)
                    safety_classes.append(class_name)

        # Routing logic
        routing = self._route(prediction_set, birads_5_safety_triggered)

        return {
            "prediction_set": prediction_set,
            "routing_decision": routing,
            "birads_5_safety_triggered": birads_5_safety_triggered,
            "conformal_classes": conformal_classes,
            "safety_classes": safety_classes,
        }

    def _route(self, prediction_set: List[str], birads_5_safety_triggered: bool) -> str:
        if "5" in prediction_set or "4C" in prediction_set or birads_5_safety_triggered:
            return "urgent_human_review"
        if len(prediction_set) == 1 and prediction_set[0] in ("1", "2"):
            return "auto_proceed"
        if len(prediction_set) <= 2:
            return "radiologist_review_recommended"
        return "radiologist_review_required"

    def validate_coverage(
        self,
        val_softmax_probs: np.ndarray,
        val_labels: np.ndarray,
        dataset_name: str,
    ) -> Dict:
        """Validate empirical coverage on a validation set.

        Args:
            val_softmax_probs: Array of shape [n_samples, 10].
            val_labels: Array of shape [n_samples] with class indices.
            dataset_name: Must match calibration dataset.

        Returns:
            Dictionary with per-class and overall coverage.
        """
        assert self.calibration_dataset == dataset_name, (
            f"Calibration dataset mismatch: {self.calibration_dataset} vs {dataset_name}"
        )

        class_names = ["0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"]
        per_class_coverage = {}
        flagged = []

        for class_idx, class_name in enumerate(class_names):
            mask = val_labels == class_idx
            if mask.sum() == 0:
                continue

            covered = 0
            total = 0
            for i in np.where(mask)[0]:
                result = self.predict_set(val_softmax_probs[i], dataset_name)
                if class_name in result["prediction_set"]:
                    covered += 1
                total += 1

            coverage = covered / total if total > 0 else 0.0
            per_class_coverage[class_name] = coverage

            # Flag if below 0.85 (accounting for finite sample error from 0.90 target)
            if coverage < (self.coverage_target - 0.05):
                flagged.append(class_name)
                logger.warning(
                    f"Class {class_name} coverage {coverage:.3f} below target {self.coverage_target - 0.05:.3f}"
                )

        overall_covered = 0
        for i in range(len(val_labels)):
            result = self.predict_set(val_softmax_probs[i], dataset_name)
            if class_names[val_labels[i]] in result["prediction_set"]:
                overall_covered += 1
        overall_coverage = overall_covered / len(val_labels) if len(val_labels) > 0 else 0.0

        return {
            "overall_coverage": overall_coverage,
            "per_class_coverage": per_class_coverage,
            "flagged_classes": flagged,
            "coverage_target": self.coverage_target,
        }

    def save(self, path: Path) -> None:
        """Save calibration state to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "thresholds": self.thresholds,
            "reliable_classes": self.reliable_classes,
            "calibration_dataset": self.calibration_dataset,
            "alpha": self.alpha,
            "coverage_target": self.coverage_target,
        }
        path.write_text(json.dumps(data, indent=2))
        logger.info(f"Saved conformal calibration to {path}")

    def load(self, path: Path) -> None:
        """Load calibration state from disk."""
        data = json.loads(path.read_text())
        self.thresholds = data["thresholds"]
        self.reliable_classes = data["reliable_classes"]
        self.calibration_dataset = data["calibration_dataset"]
        self.alpha = data.get("alpha", 0.10)
        self.coverage_target = data.get("coverage_target", 0.90)
        logger.info(f"Loaded conformal calibration from {path} for dataset {self.calibration_dataset}")
