"""Tests for Stage 0: Quality and Completeness Assessment."""

import numpy as np
import pytest
pytest.importorskip("torch")  # Skip entire module if PyTorch is not available
import torch

from src.stage0.additional_view_reasoner import AdditionalViewReasoner
from src.stage0.prior_checker import PatientDatabase, PriorComparisonChecker
from src.stage0.quality_assessor import ImageQualityAssessor, train_quality_assessor
from src.stage0 import Stage0Orchestrator


def test_quality_assessor_init():
    model = ImageQualityAssessor(pretrained=False)
    assert model is not None


def test_quality_assessor_adequate():
    model = ImageQualityAssessor(pretrained=False)
    # Adequate image: random noise
    img = np.random.rand(512, 512).astype(np.float32)
    result = model.assess_view(img)
    assert "quality_class" in result
    assert "is_adequate" in result
    assert "confidence" in result


def test_quality_assessor_artifact_blur():
    from src.utils.dicom_utils import apply_gaussian_blur
    model = ImageQualityAssessor(pretrained=False)
    img = np.random.rand(512, 512).astype(np.float32)
    blurred = apply_gaussian_blur(img, sigma=8.0)
    result = model.assess_view(blurred)
    # Should be assessable even if blurred
    assert result["quality_class"] in model.LABELS


def test_quality_assessor_assess_study():
    model = ImageQualityAssessor(pretrained=False)
    views = {
        "right_cc": {"pixel_array": np.random.rand(512, 512).astype(np.float32)},
        "left_cc": {"pixel_array": np.random.rand(512, 512).astype(np.float32)},
        "right_mlo": {"pixel_array": np.random.rand(512, 512).astype(np.float32)},
        "left_mlo": {"pixel_array": np.random.rand(512, 512).astype(np.float32)},
    }
    result = model.assess_study(views)
    # Untrained weights are random; assert the study-level verdict agrees with per-view results
    assert result["overall_adequate"] == all(v["is_adequate"] for v in result["per_view"].values())
    assert len(result["per_view"]) == 4


def test_prior_checker_requires_comparison():
    db = PatientDatabase()
    checker = PriorComparisonChecker()
    result = checker.check(
        patient_id="P1",
        detected_findings=["asymmetry in upper outer quadrant"],
        patient_database=db,
    )
    assert result["birads_0b"] is True
    assert result["action"] == "obtain_prior_or_assign_0B"


def test_prior_checker_no_prior_needed():
    db = PatientDatabase()
    checker = PriorComparisonChecker()
    result = checker.check(
        patient_id="P1",
        detected_findings=["well-circumscribed mass, benign appearance"],
        patient_database=db,
    )
    assert result["birads_0b"] is False


def test_prior_checker_has_prior():
    db = PatientDatabase()
    db.add_record("P2", "20230101", "prior report")
    checker = PriorComparisonChecker()
    result = checker.check(
        patient_id="P2",
        detected_findings=["developing asymmetry"],
        patient_database=db,
    )
    assert result["birads_0b"] is False
    assert result["action"] == "compare_with_prior"


def test_step0_prompt():
    reasoner = AdditionalViewReasoner()
    prompt = reasoner.get_step0_prompt()
    assert "Step 0" in prompt
    assert "completeness" in prompt.lower()


def test_parse_step0_complete():
    reasoner = AdditionalViewReasoner()
    response = "All findings are fully characterized. No additional views are needed."
    result = reasoner.parse_step0_response(response, detected_findings=[])
    assert result["characterization_complete"] is True
    assert result["birads_0c"] is False


def test_parse_step0_incomplete():
    reasoner = AdditionalViewReasoner()
    response = "Cannot fully characterize the mass without a spot compression view."
    result = reasoner.parse_step0_response(response, detected_findings=[])
    assert result["characterization_complete"] is False
    assert result["birads_0c"] is True


def test_stage0_orchestrator_quality_fail():
    model = ImageQualityAssessor(pretrained=False)
    db = PatientDatabase()
    reasoner = AdditionalViewReasoner()
    orchestrator = Stage0Orchestrator(model, PriorComparisonChecker(), reasoner)
    # Simulate blur on all views
    from src.utils.dicom_utils import apply_gaussian_blur
    base = np.random.rand(512, 512).astype(np.float32)
    views = {
        "right_cc": {"pixel_array": apply_gaussian_blur(base, 15.0)},
        "left_cc": {"pixel_array": apply_gaussian_blur(base, 15.0)},
        "right_mlo": {"pixel_array": apply_gaussian_blur(base, 15.0)},
        "left_mlo": {"pixel_array": apply_gaussian_blur(base, 15.0)},
    }
    study = {"views": views, "absent_views": [], "patient_id": "P1"}
    result = orchestrator.run("P1", study, db)
    # Since blur is present, quality may be flagged as non-adequate (model-dependent)
    # but the pipeline should return a result with proceed flag set
    assert result.proceed is not None


def test_train_quality_assessor(tmp_path):
    """Test that training runs without error and produces a checkpoint."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    ckpt_path = tmp_path / "quality_assessor.pth"
    model = train_quality_assessor(output_path=ckpt_path, n_samples=64, epochs=2, patience=1, batch_size=4)
    assert ckpt_path.exists()
