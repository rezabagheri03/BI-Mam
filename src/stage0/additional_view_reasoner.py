"""Stage 0C: Additional View Reasoner.

Provides the CoT Step 0 prompt text and parses the VLM response.
Does not itself call the VLM — that is the pipeline's responsibility.
"""

from typing import Dict, List, Optional

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class AdditionalViewReasoner:
    """Generates Step 0 CoT prompt and parses VLM response for completeness assessment."""

    STEP0_PROMPT = (
        "Step 0 — Completeness Assessment:\n"
        "Evaluate whether the available mammographic views are sufficient to fully characterize "
        "all identified findings. Consider:\n"
        "  - Are all findings visible in at least one projection?\n"
        "  - Are orthogonal views (CC and MLO) available for each finding to confirm 3D location?\n"
        "  - Is the finding clearly distinguishable from a summation artifact?\n"
        "  - Are adequate margins of the finding visible?\n"
        "If any finding CANNOT be fully characterized from the available views, specify:\n"
        "  (a) what type of additional imaging is needed (e.g., spot compression, magnification, "
        "ultrasound, MRI, tomosynthesis);\n"
        "  (b) which breast region or finding requires this additional imaging;\n"
        "  (c) why the current views are insufficient.\n"
        "If additional views are needed, the final BI-RADS assessment MUST be 0C (incomplete).\n"
        "If all findings are fully characterized, state explicitly: 'All findings are fully characterized.'"
    )

    def get_step0_prompt(self) -> str:
        """Return the full text of the Step 0 CoT prompt."""
        return self.STEP0_PROMPT

    def parse_step0_response(self, response_text: str, detected_findings: List[str]) -> Dict[str, any]:
        """Parse the VLM's response to Step 0.

        Args:
            response_text: The VLM's text response to the Step 0 prompt.
            detected_findings: List of finding descriptors (for context).

        Returns:
            Dictionary with:
                - birads_0c (bool): True if additional views are needed.
                - additional_imaging_type (str or None)
                - target_region (str or None)
                - characterization_complete (bool)
        """
        text_lower = response_text.lower()

        # Heuristic: look for clear indicators of completeness vs. incompleteness
        complete_indicators = [
            "all findings are fully characterized",
            "fully characterized",
            "no additional views needed",
            "sufficient for assessment",
            "complete evaluation",
        ]
        incomplete_indicators = [
            "additional imaging is needed",
            "cannot be fully characterized",
            "insufficient views",
            "0c",
            "incomplete",
            "spot compression",
            "magnification",
            "ultrasound recommended",
            "mri recommended",
            "tomosynthesis recommended",
        ]

        complete_score = sum(1 for ind in complete_indicators if ind in text_lower)
        incomplete_score = sum(1 for ind in incomplete_indicators if ind in text_lower)

        characterization_complete = complete_score > incomplete_score  # conservative: tie → incomplete

        # Try to extract additional imaging type and target region heuristically
        additional_imaging_type = None
        target_region = None

        if not characterization_complete:
            # Simple regex-like extraction (heuristic)
            for imaging_type in ["spot compression", "magnification", "ultrasound", "mri", "tomosynthesis"]:
                if imaging_type in text_lower:
                    additional_imaging_type = imaging_type
                    break
            # Look for region mentions (e.g., "upper outer quadrant", "retroareolar", etc.)
            region_keywords = [
                "upper outer quadrant", "upper inner quadrant",
                "lower outer quadrant", "lower inner quadrant",
                "central", "retroareolar", "axillary tail", "subareolar",
            ]
            for region in region_keywords:
                if region in text_lower:
                    target_region = region
                    break

        return {
            "birads_0c": not characterization_complete,
            "additional_imaging_type": additional_imaging_type,
            "target_region": target_region,
            "characterization_complete": characterization_complete,
        }
