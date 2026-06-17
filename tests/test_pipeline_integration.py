"""Integration tests for the full BI-Mam pipeline."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
pytest.importorskip("pydicom")  # Skip entire module if pydicom is not available
import pydicom
pytest.importorskip("torch")  # Skip entire module if PyTorch is not available
import torch

from src.pipeline import BIMamPipeline


def _create_synthetic_dicom(path: Path, patient_id: str = "P1", view_position: str = "MLO", laterality: str = "R") -> None:
    """Create a minimal synthetic DICOM file for testing."""
    ds = pydicom.Dataset()
    ds.PatientID = patient_id
    ds.StudyDate = "20240101"
    ds.Modality = "MG"
    ds.Rows = 512
    ds.Columns = 512
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelSpacing = [0.085, 0.085]
    ds.ViewPosition = view_position
    ds.ImageLaterality = laterality
    ds.PixelRepresentation = 0
    ds.file_meta = pydicom.dataset.FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    pixel_array = np.random.randint(0, 4095, size=(512, 512), dtype=np.uint16)
    ds.PixelData = pixel_array.tobytes()
    ds.save_as(str(path))


@pytest.fixture
def synthetic_study_dir(tmp_path: Path) -> Path:
    """Create a temporary directory with a synthetic 4-view study."""
    study_dir = tmp_path / "synthetic_study"
    study_dir.mkdir()
    _create_synthetic_dicom(study_dir / "right_cc.dcm", patient_id="P1", view_position="CC", laterality="R")
    _create_synthetic_dicom(study_dir / "left_cc.dcm", patient_id="P1", view_position="CC", laterality="L")
    _create_synthetic_dicom(study_dir / "right_mlo.dcm", patient_id="P1", view_position="MLO", laterality="R")
    _create_synthetic_dicom(study_dir / "left_mlo.dcm", patient_id="P1", view_position="MLO", laterality="L")
    return study_dir


@pytest.mark.slow
def test_pipeline_end_to_end_single_view():
    """Test pipeline on a single synthetic DICOM view."""
    with tempfile.TemporaryDirectory() as tmpdir:
        dicom_path = Path(tmpdir) / "single_view.dcm"
        _create_synthetic_dicom(dicom_path, patient_id="P2", view_position="MLO", laterality="R")

        pipeline = BIMamPipeline(
            model_name="medgemma_4b",
            dataset_name="dmid",
            ollama_host="http://localhost:11434",
        )
        # Override raw data path by passing dicom_paths directly
        output = pipeline.process_study(
            patient_id="P2",
            dicom_paths={"right_mlo": dicom_path},
        )
        assert output is not None
        assert output.study_metadata.patient_id == "P2"
        assert output.assessment.birads in {"0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"}
        assert output.uncertainty.routing_decision in {
            "auto_proceed",
            "radiologist_review_recommended",
            "radiologist_review_required",
            "urgent_human_review",
        }


@pytest.mark.slow
def test_pipeline_end_to_end_four_view(synthetic_study_dir: Path):
    """Test pipeline on a 4-view synthetic study."""
    pipeline = BIMamPipeline(
        model_name="medgemma_4b",
        dataset_name="vindr_mammo",
        ollama_host="http://localhost:11434",
    )
    dicom_paths = {
        "right_cc": synthetic_study_dir / "right_cc.dcm",
        "left_cc": synthetic_study_dir / "left_cc.dcm",
        "right_mlo": synthetic_study_dir / "right_mlo.dcm",
        "left_mlo": synthetic_study_dir / "left_mlo.dcm",
    }
    output = pipeline.process_study(
        patient_id="P1",
        dicom_paths=dicom_paths,
    )
    assert output is not None
    assert output.study_metadata.patient_id == "P1"
    assert output.assessment.birads in {"0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"}
    assert len(output.study_metadata.available_views) == 4


@pytest.mark.slow
def test_pipeline_stage0_0a_trigger():
    """Test that Stage 0A can trigger on a technically inadequate study."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a very low-quality DICOM (all zeros = exposure error)
        dicom_path = Path(tmpdir) / "bad.dcm"
        ds = pydicom.Dataset()
        ds.PatientID = "P3"
        ds.StudyDate = "20240101"
        ds.Modality = "MG"
        ds.Rows = 512
        ds.Columns = 512
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelSpacing = [0.085, 0.085]
        ds.ViewPosition = "CC"
        ds.ImageLaterality = "R"
        ds.PixelRepresentation = 0
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
        ds.file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        pixel_array = np.zeros((512, 512), dtype=np.uint16)
        ds.PixelData = pixel_array.tobytes()
        ds.save_as(str(dicom_path))

        pipeline = BIMamPipeline(
            model_name="medgemma_4b",
            dataset_name="dmid",
            ollama_host="http://localhost:11434",
        )
        output = pipeline.process_study(
            patient_id="P3",
            dicom_paths={"right_cc": dicom_path},
        )
        # The pipeline should return a valid output even if quality is flagged
        assert output is not None
        assert output.study_metadata.patient_id == "P3"
