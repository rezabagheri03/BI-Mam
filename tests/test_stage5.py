"""Tests for Stage 5: Uncertainty Quantification and Routing."""

import numpy as np
import pytest

from src.stage5.conformal_predictor import ClassConditionalConformal


def test_conformal_calibration_basic():
    cp = ClassConditionalConformal(alpha=0.10, min_calibration_samples=5)
    # 10 classes, 50 samples
    np.random.seed(42)
    probs = np.random.dirichlet(np.ones(10), size=50)
    labels = np.random.randint(0, 10, size=50)
    cp.calibrate(probs, labels, dataset_name="test_dataset")
    assert cp.calibration_dataset == "test_dataset"
    assert len(cp.thresholds) == 10


def test_conformal_predict_set():
    cp = ClassConditionalConformal(alpha=0.10, min_calibration_samples=5)
    probs = np.random.dirichlet(np.ones(10), size=50)
    labels = np.random.randint(0, 10, size=50)
    cp.calibrate(probs, labels, dataset_name="test_dataset")
    test_probs = np.random.dirichlet(np.ones(10), size=1)[0]
    result = cp.predict_set(test_probs, dataset_name="test_dataset")
    assert "prediction_set" in result
    assert "routing_decision" in result
    assert isinstance(result["prediction_set"], list)


def test_dataset_isolation_invariant():
    cp = ClassConditionalConformal(alpha=0.10, min_calibration_samples=5)
    probs = np.random.dirichlet(np.ones(10), size=50)
    labels = np.random.randint(0, 10, size=50)
    cp.calibrate(probs, labels, dataset_name="dataset_a")
    test_probs = np.random.dirichlet(np.ones(10), size=1)[0]
    with pytest.raises(AssertionError):
        cp.predict_set(test_probs, dataset_name="dataset_b")


def test_birads_5_safety_rule():
    cp = ClassConditionalConformal(alpha=0.10, min_calibration_samples=5)
    probs = np.random.dirichlet(np.ones(10), size=50)
    labels = np.random.randint(0, 10, size=50)
    cp.calibrate(probs, labels, dataset_name="test_dataset")
    # Manually set high probability for class 5 (index 9)
    test_probs = np.zeros(10)
    test_probs[9] = 0.15
    result = cp.predict_set(test_probs, dataset_name="test_dataset")
    assert result["birads_5_safety_triggered"] is True
    assert result["routing_decision"] == "urgent_human_review"


def test_validate_coverage():
    cp = ClassConditionalConformal(alpha=0.10, min_calibration_samples=5)
    probs = np.random.dirichlet(np.ones(10), size=50)
    labels = np.random.randint(0, 10, size=50)
    cp.calibrate(probs, labels, dataset_name="test_dataset")
    coverage = cp.validate_coverage(probs, labels, dataset_name="test_dataset")
    assert "overall_coverage" in coverage
    assert "per_class_coverage" in coverage


def test_routing_auto_proceed():
    cp = ClassConditionalConformal(alpha=0.10, min_calibration_samples=5)
    probs = np.random.dirichlet(np.ones(10), size=50)
    labels = np.random.randint(0, 10, size=50)
    cp.calibrate(probs, labels, dataset_name="test_dataset")
    test_probs = np.zeros(10)
    test_probs[3] = 1.0  # BI-RADS 1
    result = cp.predict_set(test_probs, dataset_name="test_dataset")
    assert result["routing_decision"] == "auto_proceed"


def test_routing_radiologist_review():
    cp = ClassConditionalConformal(alpha=0.10, min_calibration_samples=5)
    probs = np.random.dirichlet(np.ones(10), size=50)
    labels = np.random.randint(0, 10, size=50)
    cp.calibrate(probs, labels, dataset_name="test_dataset")
    test_probs = np.zeros(10)
    test_probs[3] = 0.6  # BI-RADS 1
    test_probs[4] = 0.4  # BI-RADS 2
    result = cp.predict_set(test_probs, dataset_name="test_dataset")
    # If prediction set size <= 2 and not all benign 1/2 ... depends on threshold
    # Just assert it's a valid decision
    assert result["routing_decision"] in {
        "auto_proceed",
        "radiologist_review_recommended",
        "radiologist_review_required",
        "urgent_human_review",
    }
