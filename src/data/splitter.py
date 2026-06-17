"""Patient-level stratified dataset splitting for BI-Mam."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.model_selection import StratifiedShuffleSplit

from src.utils.logging_utils import get_logger
from src.utils.mlflow_utils import log_split_statistics

logger = get_logger(__name__)


@dataclass
class SplitResult:
    train: List[str] = field(default_factory=list)
    validation: List[str] = field(default_factory=list)
    test: List[str] = field(default_factory=list)
    seed: int = 42
    timestamp: str = ""
    dataset_name: str = ""
    class_distribution: Dict[str, Dict[str, int]] = field(default_factory=dict)


class ProperValidationProtocol:
    """Stratified splitting at the patient level.

    Produces 80% train / 10% validation / 10% test splits.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def split(
        self,
        patient_ids: List[str],
        labels: List[str],
        dataset_name: str = "dataset",
    ) -> SplitResult:
        """Split patients into train/val/test with stratification.

        Args:
            patient_ids: List of patient IDs.
            labels: List of patient-level labels (same length as patient_ids).
            dataset_name: Name of the dataset for artifact naming.

        Returns:
            SplitResult with patient IDs per split and statistics.
        """
        if len(patient_ids) != len(labels):
            raise ValueError("patient_ids and labels must have the same length")

        # First split: 80% train, 20% temp (val+test)
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=self.seed)
        train_idx, temp_idx = next(sss1.split(patient_ids, labels))

        temp_patients = [patient_ids[i] for i in temp_idx]
        temp_labels = [labels[i] for i in temp_idx]

        # Second split: 50% val, 50% test of the temp set (10% each overall)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=self.seed)
        val_idx, test_idx = next(sss2.split(temp_patients, temp_labels))

        train = [patient_ids[i] for i in train_idx]
        validation = [temp_patients[i] for i in val_idx]
        test = [temp_patients[i] for i in test_idx]

        # Verify zero overlap
        train_set = set(train)
        val_set = set(validation)
        test_set = set(test)
        assert len(train_set & val_set) == 0, "Train and validation overlap detected"
        assert len(train_set & test_set) == 0, "Train and test overlap detected"
        assert len(val_set & test_set) == 0, "Validation and test overlap detected"

        result = SplitResult(
            train=train,
            validation=validation,
            test=test,
            seed=self.seed,
            timestamp=datetime.utcnow().isoformat(),
            dataset_name=dataset_name,
            class_distribution={
                "train": self._class_distribution(train, patient_ids, labels),
                "validation": self._class_distribution(validation, patient_ids, labels),
                "test": self._class_distribution(test, patient_ids, labels),
            },
        )

        logger.info(
            f"Split {dataset_name}: train={len(train)}, val={len(validation)}, test={len(test)}"
        )
        for split_name, dist in result.class_distribution.items():
            logger.info(f"  {split_name} distribution: {dist}")

        log_split_statistics(result.class_distribution)

        return result

    def save(self, result: SplitResult, output_dir: Path) -> Path:
        """Save the split to a JSON file for reproducibility."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{result.dataset_name}_splits.json"
        data = {
            "seed": result.seed,
            "timestamp": result.timestamp,
            "dataset_name": result.dataset_name,
            "train": result.train,
            "validation": result.validation,
            "test": result.test,
            "class_distribution": result.class_distribution,
        }
        path.write_text(json.dumps(data, indent=2))
        logger.info(f"Saved split to {path}")
        return path

    def _class_distribution(
        self, split_ids: List[str], all_ids: List[str], all_labels: List[str]
    ) -> Dict[str, int]:
        """Compute class distribution for a split."""
        id_to_label = {pid: lbl for pid, lbl in zip(all_ids, all_labels)}
        dist: Dict[str, int] = {}
        for pid in split_ids:
            lbl = id_to_label.get(pid, "UNKNOWN")
            dist[lbl] = dist.get(lbl, 0) + 1
        return dist
