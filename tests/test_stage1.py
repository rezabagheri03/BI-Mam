"""Tests for Stage 1: Multi-Resolution DICOM Pipeline."""

import numpy as np
import pytest
pytest.importorskip("torch")  # Skip entire module if PyTorch is not available

from src.stage1.multi_resolution_pipeline import MultiResolutionMammoPipeline
from src.stage1.mil_aggregator import create_mil_aggregator


def test_create_composite_four_views():
    pipeline = MultiResolutionMammoPipeline()
    views = {
        "views": {
            "right_cc": {"pixel_array": np.random.rand(1024, 1024).astype(np.float32)},
            "left_cc": {"pixel_array": np.random.rand(1024, 1024).astype(np.float32)},
            "right_mlo": {"pixel_array": np.random.rand(1024, 1024).astype(np.float32)},
            "left_mlo": {"pixel_array": np.random.rand(1024, 1024).astype(np.float32)},
        }
    }
    composite, meta = pipeline.create_composite(views)
    assert composite.shape == (512, 512)
    assert meta["n_views"] == 4
    assert meta["layout"] == "2x2"


def test_create_composite_single_view():
    pipeline = MultiResolutionMammoPipeline()
    views = {
        "views": {
            "right_cc": {"pixel_array": np.random.rand(1024, 1024).astype(np.float32)},
        }
    }
    composite, meta = pipeline.create_composite(views)
    assert composite.shape == (512, 512)
    assert meta["n_views"] == 1


def test_extract_roi_patch():
    pipeline = MultiResolutionMammoPipeline()
    image = np.random.rand(1024, 1024).astype(np.float32)
    center = (0.5, 0.5)
    patch, meta = pipeline.extract_roi_patch(image, center, patch_size_mm=40.0, pixel_spacing=(0.085, 0.085))
    assert patch.shape == (512, 512)
    assert meta["pixel_spacing_fallback"] is False


def test_extract_roi_patch_fallback():
    pipeline = MultiResolutionMammoPipeline()
    image = np.random.rand(1024, 1024).astype(np.float32)
    center = (0.2, 0.8)
    patch, meta = pipeline.extract_roi_patch(image, center, patch_size_mm=40.0, pixel_spacing=None)
    assert patch.shape == (512, 512)
    assert meta["pixel_spacing_fallback"] is True


def test_extract_roi_patch_boundary():
    pipeline = MultiResolutionMammoPipeline()
    image = np.random.rand(512, 512).astype(np.float32)
    center = (0.05, 0.05)
    patch, meta = pipeline.extract_roi_patch(image, center, patch_size_mm=40.0, pixel_spacing=(0.1, 0.1))
    assert patch.shape == (512, 512)


def test_synthesize_reports():
    pipeline = MultiResolutionMammoPipeline()
    global_report = {"candidate_regions": [{"view": "right_cc", "finding_type": "mass"}]}
    patch_reports = [{"patch_image": np.zeros((512, 512)), "patch_metadata": {}, "region_info": {}}]
    patient_metadata = {"patient_id": "P1"}
    merged = pipeline.synthesize_reports(global_report, patch_reports, patient_metadata)
    assert merged["n_patches"] == 1


def test_sequential_mil_aggregator():
    agg = create_mil_aggregator("A", vlm_client=None, prompt_selector=None)
    study = {"views": {"right_cc": {"pixel_array": np.zeros((512, 512))}}, "absent_views": ["left_cc", "right_mlo", "left_mlo"]}
    result = agg.aggregate(study, patient_id="P1")
    assert "per_view_findings" in result


def test_multi_image_mil_aggregator_stub():
    agg = create_mil_aggregator("B", vlm_client=None)
    with pytest.raises(NotImplementedError):
        agg.aggregate({}, patient_id="P1")


def test_attention_mil_aggregator():
    agg = create_mil_aggregator("C", embed_dim=256, num_classes=10)
    import torch
    emb = torch.randn(2, 4, 256)  # batch=2, n_views=4, embed_dim=256
    output = agg.forward(emb)
    assert output["class_probabilities"].shape == (2, 10)
    assert output["view_importance_scores"].shape == (2, 4)


def test_attention_mil_numpy_interface():
    agg = create_mil_aggregator("C", embed_dim=256, num_classes=10)
    emb = np.random.randn(4, 256).astype(np.float32)
    result = agg.aggregate(emb, patient_id="P1")
    assert "driving_view" in result
