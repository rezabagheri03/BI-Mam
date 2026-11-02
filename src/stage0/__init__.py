"""Stage 0: Quality and Completeness Assessment.

Includes:
- Branch 0A: Image Quality Assessor
- Branch 0B: Prior Comparison Checker
- Branch 0C: Additional View Reasoner
- Stage0Orchestrator: Integrates all three branches
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.stage0.additional_view_reasoner import AdditionalViewReasoner
from src.stage0.prior_checker import PatientDatabase, PriorComparisonChecker
from src.stage0.quality_assessor import ImageQualityAssessor
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class Stage0Result:
    """Result container for Stage 0 orchestration."""

    birads_0a: bool = False
    birads_0a_reason: Optional[str] = None
    birads_0b: bool = False
    birads_0b_reason: Optional[str] = None
    birads_0c: bool = False
    birads_0c_additional_imaging: Optional[str] = None
    birads_0c_target_region: Optional[str] = None
    characterization_complete: bool = True
    proceed: bool = True
    per_view_quality: Dict[str, Any] = field(default_factory=dict)
    step0_prompt: Optional[str] = None


class Stage0Orchestrator:
    """Orchestrates Stage 0 branches and decides whether to proceed."""

    def __init__(
        self,
        quality_assessor: ImageQualityAssessor,
        prior_checker: PriorComparisonChecker,
        view_reasoner: AdditionalViewReasoner,
    ) -> None:
        self.quality_assessor = quality_assessor
        self.prior_checker = prior_checker
        self.view_reasoner = view_reasoner

    def run(
        self,
        patient_id: str,
        views_dict: Dict[str, Any],
        patient_db: PatientDatabase,
        detected_findings: Optional[List[str]] = None,
    ) -> Stage0Result:
        """Run all Stage 0 branches in sequence.

        1. Run Branch 0A (quality). If any view inadequate, return 0A immediately.
        2. Run Branch 0B (prior). If prior needed, return 0B immediately.
        3. If 0A and 0B pass, provide Step 0 prompt for Stage 2 injection.

        Args:
            patient_id: Patient identifier.
            views_dict: Dictionary from StudyLoader (views and metadata).
            patient_db: Patient database for prior checking.
            detected_findings: Optional list of finding descriptors from prior knowledge or screening.

        Returns:
            Stage0Result with all branch outcomes and proceed flag.
        """
        result = Stage0Result()
        detected_findings = detected_findings or []

        # Branch 0A: Image Quality Assessment
        quality_results = self.quality_assessor.assess_study(views_dict.get("views", {}))
        result.per_view_quality = quality_results.get("per_view", {})

        if not quality_results.get("overall_adequate", True):
            result.birads_0a = True
            result.birads_0a_reason = "One or more views have technical inadequacy"
            result.proceed = False
            logger.info(f"Stage 0A triggered for patient {patient_id}")
            return result

        # Branch 0B: Prior Comparison
        prior_result = self.prior_checker.check(
            patient_id, 
            detected_findings=detected_findings, 
            patient_database=patient_db
        )
        if prior_result.get("birads_0b", False):
            result.birads_0b = True
            result.birads_0b_reason = prior_result.get("reason", "Prior comparison required")
            result.proceed = False
            logger.info(f"Stage 0B triggered for patient {patient_id}")
            return result

        # Branch 0C: Prepare Step 0 prompt (will be injected in Stage 2)
        result.step0_prompt = self.view_reasoner.get_step0_prompt()
        result.characterization_complete = True  # Will be re-evaluated after VLM response in Stage 2

        logger.info(f"Stage 0 passed for patient {patient_id}; proceeding to Stage 1")
        return result
