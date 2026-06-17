"""Tests for Stage 4: Report Generation with Guardrails."""

import pytest
from pydantic import ValidationError

from src.stage4.consistency_checker import MedNLIConsistencyChecker
from src.stage4.output_validator import BIMamOutput, validate_output, derive_suspicion_from_birads


def test_derive_suspicion_from_birads():
    assert derive_suspicion_from_birads("1") == "healthy"
    assert derive_suspicion_from_birads("2") == "benign"
    assert derive_suspicion_from_birads("3") == "probably_benign"
    assert derive_suspicion_from_birads("4A") == "suspicious"
    assert derive_suspicion_from_birads("5") == "highly_suspicious"
    assert derive_suspicion_from_birads("0A") == "incomplete"


def test_consistency_checker_rule_normal_high_birads():
    checker = MedNLIConsistencyChecker(use_nli=False)
    consistent, ctype = checker.check_consistency(
        findings="No findings. Normal mammogram.",
        birads="4C",
        suspicion="suspicious",
    )
    assert consistent is False
    assert ctype == "RULE_NORMAL_HIGH_BIRADS"


def test_consistency_checker_rule_birads_suspicion_mismatch():
    checker = MedNLIConsistencyChecker(use_nli=False)
    # Rule 4: Suspicion is "suspicious" AND BI-RADS is 1 or 2 → contradiction
    consistent, ctype = checker.check_consistency(
        findings="Highly suspicious spiculated mass.",
        birads="1",
        suspicion="suspicious",
    )
    assert consistent is False
    assert ctype == "RULE_BIRADS_SUSPICION_MISMATCH"


def test_consistency_checker_zero_not_incomplete():
    checker = MedNLIConsistencyChecker(use_nli=False)
    consistent, ctype = checker.check_consistency(
        findings="Additional views needed.",
        birads="0A",
        suspicion="suspicious",  # wrong: should be incomplete
    )
    assert consistent is False
    assert ctype == "RULE_ZERO_NOT_INCOMPLETE"


def test_consistency_checker_pass():
    checker = MedNLIConsistencyChecker(use_nli=False)
    consistent, ctype = checker.check_consistency(
        findings="Suspicious mass with irregular margins.",
        birads="4B",
        suspicion="suspicious",
    )
    assert consistent is True
    assert ctype == "NONE"


def test_validate_output_rejects_invalid_birads():
    raw = {
        "study_metadata": {
            "patient_id": "P1",
            "available_views": ["right_cc"],
            "processing_timestamp": "2024-01-01T00:00:00Z",
            "is_proxy_label": False,
        },
        "image_quality": {
            "overall_adequate": True,
            "per_view_quality": {},
        },
        "completeness_assessment": {
            "birads_0a": False,
            "birads_0b": False,
            "birads_0c": False,
            "characterization_complete": True,
            "proceed": True,
        },
        "findings": {
            "narrative": "Normal",
            "structured_findings": [],
            "density": "B",
        },
        "assessment": {
            "birads": "6",  # INVALID
            "suspicion": "healthy",
        },
        "temporal_comparison": {},
        "uncertainty": {
            "prediction_set": ["6"],
            "routing_decision": "auto_proceed",
        },
        "consistency_check": {
            "internal_consistency": True,
            "contradiction_type": None,
        },
        "explainability": {},
        "provenance": {
            "model_name": "medgemma_4b",
            "prompt_template": "test",
            "processing_time_seconds": 1.0,
        },
    }
    output, error = validate_output(raw)
    assert output is None
    assert error is not None
    assert "validation_error" in error


def test_validate_output_overwrites_suspicion():
    raw = {
        "study_metadata": {
            "patient_id": "P1",
            "available_views": ["right_cc"],
            "processing_timestamp": "2024-01-01T00:00:00Z",
            "is_proxy_label": False,
        },
        "image_quality": {
            "overall_adequate": True,
            "per_view_quality": {},
        },
        "completeness_assessment": {
            "birads_0a": False,
            "birads_0b": False,
            "birads_0c": False,
            "characterization_complete": True,
            "proceed": True,
        },
        "findings": {
            "narrative": "Normal",
            "structured_findings": [],
            "density": "B",
        },
        "assessment": {
            "birads": "2",
            "suspicion": "suspicious",  # will be overwritten
        },
        "temporal_comparison": {},
        "uncertainty": {
            "prediction_set": ["2"],
            "routing_decision": "auto_proceed",
        },
        "consistency_check": {
            "internal_consistency": True,
            "contradiction_type": None,
        },
        "explainability": {},
        "provenance": {
            "model_name": "medgemma_4b",
            "prompt_template": "test",
            "processing_time_seconds": 1.0,
        },
    }
    output, error = validate_output(raw)
    assert output is not None
    assert error is None
    assert output.assessment.suspicion == "benign"
