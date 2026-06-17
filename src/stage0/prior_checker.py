"""Stage 0B: Prior Comparison Checker.

Rule-based system with no neural network components.
Determines whether a study requires prior comparison (BI-RADS 0B).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class PatientHistory:
    patient_id: str
    study_dates: List[str] = field(default_factory=list)
    prior_reports: List[str] = field(default_factory=list)


class PatientDatabase:
    """Simple in-memory or CSV-backed patient database."""

    def __init__(self, data_path: Optional[Path] = None) -> None:
        self._records: Dict[str, PatientHistory] = {}
        if data_path is not None and data_path.exists():
            self._load_from_csv(data_path)

    def _load_from_csv(self, path: Path) -> None:
        import csv
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = row["patient_id"]
                if pid not in self._records:
                    self._records[pid] = PatientHistory(patient_id=pid)
                self._records[pid].study_dates.append(row.get("study_date", ""))
                self._records[pid].prior_reports.append(row.get("report", ""))

    def has_prior_study(self, patient_id: str) -> bool:
        """Return True if the patient has at least one prior study."""
        return patient_id in self._records and len(self._records[patient_id].study_dates) > 0

    def get_prior_study_date(self, patient_id: str) -> Optional[str]:
        """Return the most recent prior study date, or None."""
        if patient_id not in self._records:
            return None
        dates = [d for d in self._records[patient_id].study_dates if d]
        if not dates:
            return None
        return max(dates)  # Lexicographic max for YYYYMMMDD

    def add_record(self, patient_id: str, study_date: str, report: str = "") -> None:
        if patient_id not in self._records:
            self._records[patient_id] = PatientHistory(patient_id=patient_id)
        self._records[patient_id].study_dates.append(study_date)
        self._records[patient_id].prior_reports.append(report)


class PriorComparisonChecker:
    """Determines if a study requires prior comparison (BI-RADS 0B)."""

    # Findings that require prior comparison (complete list from paper)
    FINDINGS_REQUIRING_COMPARISON = [
        "asymmetry",
        "focal_asymmetry",
        "global_asymmetry",
        "architectural_distortion",
        "new_density",
        "developing_asymmetry",
    ]

    def check(
        self,
        patient_id: str,
        detected_findings: List[str],
        patient_database: PatientDatabase,
    ) -> Dict[str, any]:
        """Check if prior comparison is needed.

        Args:
            patient_id: Patient identifier.
            detected_findings: List of finding descriptor strings.
            patient_database: PatientDatabase instance.

        Returns:
            Dictionary with:
                - birads_0b (bool)
                - reason (str or None)
                - findings_requiring_comparison (list)
                - action (str or None)
        """
        findings_requiring = []
        for finding in detected_findings:
            finding_lower = finding.lower()
            for keyword in self.FINDINGS_REQUIRING_COMPARISON:
                if keyword.lower() in finding_lower:
                    findings_requiring.append(finding)
                    break

        if not findings_requiring:
            return {
                "birads_0b": False,
                "reason": None,
                "findings_requiring_comparison": [],
                "action": None,
            }

        # If there are findings requiring comparison, check if we have a prior
        if patient_database.has_prior_study(patient_id):
            return {
                "birads_0b": False,
                "reason": None,
                "findings_requiring_comparison": findings_requiring,
                "action": "compare_with_prior",
            }

        return {
            "birads_0b": True,
            "reason": (
                f"Findings requiring comparison detected: {findings_requiring}. "
                "No prior study available."
            ),
            "findings_requiring_comparison": findings_requiring,
            "action": "obtain_prior_or_assign_0B",
        }
