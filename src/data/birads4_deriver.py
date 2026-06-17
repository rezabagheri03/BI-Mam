"""BI-RADS 4 subcategory derivation from morphological rules.

All outputs derived from proxy labels must carry is_proxy_label=True.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class BIRADS4SubcategoryResult:
    patient_id: str
    subcategory: str  # '4A', '4B', '4C', '4B_UNCERTAIN'
    is_proxy_label: bool = True
    finding_descriptors: List[str] = None
    reason: str = ""


class BIRADS4SubcategoryDeriver:
    """Derive BI-RADS 4 subcategories from morphological descriptors.

    Implements rules from Section 4.3 of the paper.
    """

    # Keywords indicating low suspicion (4A)
    LOW_SUSPICION_KEYWORDS = [
        "oval", "round", "circumscribed", "well-defined", "smooth margin",
        "macrocalcification", "coarse", "popcorn", "milk of calcium",
        "intramammary lymph node", "simple cyst",
    ]

    # Keywords indicating high suspicion (4C)
    HIGH_SUSPICION_KEYWORDS = [
        "spiculated", "irregular", "angular margin", "indistinct", "microcalcification",
        "fine pleomorphic", "linear branching", "amorphous", "architectural distortion",
        "asymmetry", "developing asymmetry", "tethering", "nipple retraction",
    ]

    # Keywords indicating intermediate suspicion (4B)
    INTERMEDIATE_SUSPICION_KEYWORDS = [
        "lobulated", "ill-defined", "obscured", "microlobulated",
        "grouped calcifications", " heterogeneous",
    ]

    def derive(self, patient_id: str, finding_descriptors: List[str]) -> BIRADS4SubcategoryResult:
        """Derive subcategory from finding descriptors.

        Args:
            patient_id: Patient identifier.
            finding_descriptors: List of finding descriptor strings.

        Returns:
            BIRADS4SubcategoryResult with subcategory and proxy flag.
        """
        text = " ".join(finding_descriptors).lower()

        low_score = sum(1 for kw in self.LOW_SUSPICION_KEYWORDS if kw in text)
        high_score = sum(1 for kw in self.HIGH_SUSPICION_KEYWORDS if kw in text)
        inter_score = sum(1 for kw in self.INTERMEDIATE_SUSPICION_KEYWORDS if kw in text)

        if low_score > 0 and high_score == 0 and inter_score == 0:
            subcategory = "4A"
            reason = "Low suspicion morphological descriptors only"
        elif high_score > 0 and low_score == 0 and inter_score == 0:
            subcategory = "4C"
            reason = "High suspicion morphological descriptors only"
        elif inter_score > 0 and low_score == 0 and high_score == 0:
            subcategory = "4B"
            reason = "Intermediate suspicion morphological descriptors only"
        elif low_score > 0 and high_score > 0:
            subcategory = "4B_UNCERTAIN"
            reason = "Mixed low and high suspicion descriptors"
        elif inter_score > 0:
            subcategory = "4B"
            reason = "Intermediate or mixed descriptors"
        else:
            subcategory = "4B_UNCERTAIN"
            reason = "No clear morphological pattern identified"

        return BIRADS4SubcategoryResult(
            patient_id=patient_id,
            subcategory=subcategory,
            is_proxy_label=True,
            finding_descriptors=finding_descriptors,
            reason=reason,
        )

    def process_all_cases(
        self,
        cases: List[Tuple[str, List[str]]],
        output_dir: Optional[Path] = None,
    ) -> Dict[str, BIRADS4SubcategoryResult]:
        """Process all BI-RADS 4 cases and optionally write uncertain cases to CSV.

        Args:
            cases: List of (patient_id, finding_descriptors) tuples.
            output_dir: Directory to write audit CSV.

        Returns:
            Dictionary mapping patient_id to result.
        """
        results = {}
        uncertain_cases = []
        distribution = {"4A": 0, "4B": 0, "4C": 0, "4B_UNCERTAIN": 0}

        for patient_id, descriptors in cases:
            result = self.derive(patient_id, descriptors)
            results[patient_id] = result
            distribution[result.subcategory] = distribution.get(result.subcategory, 0) + 1
            if result.subcategory == "4B_UNCERTAIN":
                uncertain_cases.append(result)

        logger.info(f"BI-RADS 4 subcategory distribution: {distribution}")

        if output_dir is not None and uncertain_cases:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = output_dir / "birads4_uncertain_cases.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["patient_id", "subcategory", "reason", "finding_descriptors"])
                for case in uncertain_cases:
                    writer.writerow([case.patient_id, case.subcategory, case.reason, "; ".join(case.finding_descriptors)])
            logger.info(f"Wrote {len(uncertain_cases)} uncertain cases to {csv_path}")

        return results
