"""Tests for Stage 2: RAG and Dynamic Prompting."""

import numpy as np
import pytest

from src.stage2.dynamic_prompt_selector import DynamicPromptSelector, GEOMETRY_CODES
from src.stage2.token_manager import ModelAwarePromptManager


def test_dynamic_prompt_selector_metadata():
    selector = DynamicPromptSelector()
    code, confidence = selector.detect_geometry(
        dicom_metadata={"view_position": "MLO", "image_laterality": "R"},
        dataset_name=None,
    )
    assert code == "single_view_mlo_right"
    assert confidence == "dicom_metadata"


def test_dynamic_prompt_selector_dataset_vindr():
    selector = DynamicPromptSelector()
    # When n_views is present in DICOM metadata, Priority 1 (dicom_metadata) wins
    code, confidence = selector.detect_geometry(
        dicom_metadata={"n_views": 4},
        dataset_name="vindr_mammo",
    )
    assert code == "four_view_composite"
    assert confidence == "dicom_metadata"

    # When DICOM metadata is absent, dataset heuristic wins
    code2, confidence2 = selector.detect_geometry(
        dicom_metadata={},
        dataset_name="vindr_mammo",
    )
    assert code2 == "four_view_composite"
    assert confidence2 == "dataset_heuristic"


def test_dynamic_prompt_selector_dataset_dmid():
    selector = DynamicPromptSelector()
    code, confidence = selector.detect_geometry(
        dicom_metadata={},
        dataset_name="dmid",
        image_path=None,
        image_array=np.random.rand(1024, 768).astype(np.float32),
    )
    assert code in GEOMETRY_CODES
    assert confidence in {"dicom_metadata", "dataset_heuristic", "aspect_ratio_fallback"}


def test_detect_geometry_from_study_four_views():
    """Test that a 4-view study is correctly detected as four_view_composite."""
    selector = DynamicPromptSelector()
    study = {
        "views": {
            "right_cc": {"pixel_array": np.zeros((512, 512))},
            "left_cc": {"pixel_array": np.zeros((512, 512))},
            "right_mlo": {"pixel_array": np.zeros((512, 512))},
            "left_mlo": {"pixel_array": np.zeros((512, 512))},
        },
        "absent_views": [],
        "patient_id": "P1",
    }
    code, confidence = selector.detect_geometry_from_study(study)
    assert code == "four_view_composite", f"Expected four_view_composite, got {code}"
    assert confidence == "dicom_metadata"


def test_detect_geometry_from_study_single_view():
    """Test that a single-view study is correctly detected."""
    selector = DynamicPromptSelector()
    study = {
        "views": {
            "left_cc": {"pixel_array": np.zeros((512, 512))},
        },
        "absent_views": ["right_cc", "right_mlo", "left_mlo"],
        "patient_id": "P2",
    }
    code, confidence = selector.detect_geometry_from_study(study)
    assert code == "single_view_cc_left", f"Expected single_view_cc_left, got {code}"


def test_all_prompts_exist():
    selector = DynamicPromptSelector()
    for code in GEOMETRY_CODES:
        prompt = selector.get_prompt(code)
        assert isinstance(prompt, str)
        assert len(prompt) > 0


def test_model_aware_prompt_manager_token_estimation():
    manager = ModelAwarePromptManager()
    text = "This is a test prompt for mammography report generation."
    n_tokens = manager.estimate_tokens(text, "medgemma_4b")
    assert n_tokens > 0


def test_build_prompt_structure():
    manager = ModelAwarePromptManager()
    from src.stage0 import Stage0Result
    stage0 = Stage0Result(proceed=True, step0_prompt="Step 0: completeness check")
    result = manager.build_prompt(
        model_name="medgemma_4b",
        geometry_code="four_view_composite",
        rag_examples=[{"birads_class": "2", "report_text": "Normal mammogram"}],
        stage0_result=stage0,
    )
    assert "prompt" in result
    assert "metadata" in result
    assert result["metadata"]["n_rag_examples"] <= 10


def test_build_prompt_with_json_cot_no_crash():
    """Test that JSON CoT instructions (with curly braces) do not crash the prompt builder."""
    manager = ModelAwarePromptManager()
    from src.stage0 import Stage0Result
    stage0 = Stage0Result(proceed=True, step0_prompt="")
    
    # This was the original bug: JSON with curly braces in format() caused KeyError
    result = manager.build_prompt(
        model_name="qwen25_vl_7b",  # structured_json CoT
        geometry_code="single_view_cc_right",
        rag_examples=[],
        stage0_result=stage0,
    )
    assert "prompt" in result
    assert result["prompt"] is not None
    assert isinstance(result["prompt"], str)
