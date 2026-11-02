"""Stage 4: Output Validator with Pydantic BIMamOutput Schema.

Validates pipeline outputs against the structured schema, derives suspicion deterministically,
and enforces consistency checks.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.stage4.consistency_checker import MedNLIConsistencyChecker
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Nested Pydantic models for BIMamOutput
# ---------------------------------------------------------------------------

class PerViewQuality(BaseModel):
    quality_class: Literal["adequate", "blur", "position_error", "exposure_error"]
    is_adequate: bool
    confidence: float = Field(ge=0.0, le=1.0)


class ImageQuality(BaseModel):
    overall_adequate: bool
    per_view_quality: Dict[str, PerViewQuality]


class CompletenessAssessment(BaseModel):
    birads_0a: bool
    birads_0a_reason: Optional[str] = None
    birads_0b: bool
    birads_0b_reason: Optional[str] = None
    birads_0c: bool
    birads_0c_additional_imaging: Optional[str] = None
    birads_0c_target_region: Optional[str] = None
    characterization_complete: bool
    proceed: bool


class StructuredFinding(BaseModel):
    finding_id: Optional[str] = None
    finding_type: Literal["mass", "calcification", "asymmetry", "architectural_distortion", "none"]
    view: Optional[str] = None
    location: Optional[str] = None
    birads_descriptors: Optional[Dict[str, Any]] = None
    driving_view: Optional[bool] = None
    orthogonal_confirmed: Optional[bool] = None


class Findings(BaseModel):
    narrative: str
    structured_findings: List[StructuredFinding]
    density: Optional[Literal["A", "B", "C", "D"]] = None


class Assessment(BaseModel):
    birads: Literal["0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"]
    suspicion: Literal["healthy", "benign", "probably_benign", "suspicious", "highly_suspicious", "incomplete"]

    @field_validator("suspicion")
    def suspicion_is_derived(cls, v):
        # Suspicion is derived deterministically from BI-RADS; the model should not generate it.
        # This validator is informational — we overwrite it in post-processing anyway.
        return v


class TemporalComparison(BaseModel):
    has_prior: Optional[bool] = None
    prior_study_date: Optional[str] = None
    changes_from_prior: Optional[str] = None


class Uncertainty(BaseModel):
    prediction_set: List[str]
    routing_decision: Literal["auto_proceed", "radiologist_review_recommended", "radiologist_review_required", "urgent_human_review"]
    conformal_coverage_target: float = 0.90
    class_probabilities: Optional[Dict[str, float]] = None


class ConsistencyCheck(BaseModel):
    internal_consistency: bool
    contradiction_type: Optional[str] = None
    nli_check_performed: bool = False


class Explainability(BaseModel):
    driving_view: Optional[str] = None
    view_attribution_percentages: Optional[Dict[str, float]] = None
    rag_examples_used: Optional[List[str]] = None


class Provenance(BaseModel):
    model_name: str
    prompt_template: str
    processing_time_seconds: float
    gpu_memory_mb: Optional[float] = None
    rag_examples_count: Optional[int] = None
    cot_used: Optional[bool] = None
    stage_errors: Optional[Dict[str, str]] = None


class StudyMetadata(BaseModel):
    patient_id: str
    study_date: Optional[str] = None
    available_views: List[Literal["right_cc", "left_cc", "right_mlo", "left_mlo"]]
    processing_timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
    is_proxy_label: bool = False


class BIMamOutput(BaseModel):
    study_metadata: StudyMetadata
    image_quality: ImageQuality
    completeness_assessment: CompletenessAssessment
    findings: Findings
    assessment: Assessment
    temporal_comparison: TemporalComparison
    uncertainty: Uncertainty
    consistency_check: ConsistencyCheck
    explainability: Explainability
    provenance: Provenance


# ---------------------------------------------------------------------------
# Deterministic suspicion mapping
# ---------------------------------------------------------------------------

BIRADS_TO_SUSPICION = {
    "0A": "incomplete",
    "0B": "incomplete",
    "0C": "incomplete",
    "1": "healthy",
    "2": "benign",
    "3": "probably_benign",
    "4A": "suspicious",
    "4B": "suspicious",
    "4C": "suspicious",
    "5": "highly_suspicious",
}


def derive_suspicion_from_birads(birads_code: str) -> str:
    """Derive suspicion level deterministically from BI-RADS.

    Suspicion is derived deterministically from BI-RADS. It is not a model output.
    """
    return BIRADS_TO_SUSPICION.get(birads_code, "incomplete")


# ---------------------------------------------------------------------------
# Validation function
# ---------------------------------------------------------------------------


def validate_output(raw_dict: Dict[str, Any]) -> Tuple[Optional[BIMamOutput], Optional[Dict[str, Any]]]:
    """Validate raw pipeline output against BIMamOutput schema.

    Overwrites suspicion with deterministic value regardless of model output.
    Runs MedNLI consistency check and adds result.

    Returns:
        (validated_output, error_report)
        If validation succeeds, error_report is None.
        If validation fails, validated_output is None and error_report is a dict.
    """
    # Overwrite suspicion deterministically before validation
    try:
        birads = raw_dict.get("assessment", {}).get("birads", "")
        if birads and isinstance(birads, str):
            raw_dict["assessment"]["suspicion"] = derive_suspicion_from_birads(birads)
        else:
            # If birads is empty or missing, set a safe default to avoid validation failure
            raw_dict["assessment"]["suspicion"] = "incomplete"
    except Exception:
        pass

    try:
        output = BIMamOutput(**raw_dict)
    except ValidationError as e:
        logger.error(f"Output validation failed: {e}")
        error_report = {
            "validation_error": str(e),
            "errors": e.errors(),
        }
        return None, error_report

    # Consistency check
    checker = MedNLIConsistencyChecker(use_nli=False)
    is_consistent, contradiction_type = checker.check_consistency(
        findings=output.findings.narrative,
        birads=output.assessment.birads,
        suspicion=output.assessment.suspicion,
    )
    output.consistency_check.internal_consistency = is_consistent
    output.consistency_check.contradiction_type = contradiction_type
    output.consistency_check.nli_check_performed = False

    if not is_consistent:
        logger.warning(f"Consistency check failed: {contradiction_type}")

    return output, None
