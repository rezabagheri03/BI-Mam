"""Dataset-free tests for the local web workspace (static UI + new endpoints)."""

import base64
import tempfile
from pathlib import Path

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def _make_dicom(path: Path, patient_id: str = "WEB1", view_position: str = "CC", laterality: str = "R") -> None:
    ds = pydicom.Dataset()
    ds.PatientID = patient_id
    ds.StudyDate = "20260101"
    ds.Modality = "MG"
    ds.Rows = ds.Columns = 256
    ds.BitsAllocated = ds.BitsStored = 16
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
    ds.PixelData = np.random.randint(0, 4095, (256, 256), dtype=np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def test_index_page_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "BI-Mam" in response.text


def test_static_assets_served():
    for name, expected in [("app.js", "javascript"), ("app.css", "css")]:
        response = client.get(f"/assets/{name}")
        assert response.status_code == 200, name
        assert expected in response.headers["content-type"], name


def test_preview_detects_view_and_renders_png():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "mammo.dcm"
        _make_dicom(path, view_position="MLO", laterality="L")
        with path.open("rb") as handle:
            response = client.post("/preview", files={"dicom_file": ("mammo.dcm", handle, "application/dicom")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["view_key"] == "left_mlo"
    assert base64.b64decode(body["png_base64"])[:8] == b"\x89PNG\r\n\x1a\n"


def test_preview_rejects_non_dicom():
    response = client.post("/preview", files={"dicom_file": ("bad.dcm", b"not dicom", "application/dicom")})
    assert response.status_code == 400


def test_process_study_returns_one_report_and_saves_history():
    with tempfile.TemporaryDirectory() as tmpdir:
        right_cc = Path(tmpdir) / "right_cc.dcm"
        left_mlo = Path(tmpdir) / "left_mlo.dcm"
        _make_dicom(right_cc, view_position="CC", laterality="R")
        _make_dicom(left_mlo, view_position="MLO", laterality="L")
        with right_cc.open("rb") as first, left_mlo.open("rb") as second:
            response = client.post(
                "/process-study",
                files=[
                    ("dicom_files", ("right_cc.dcm", first, "application/dicom")),
                    ("dicom_files", ("left_mlo.dcm", second, "application/dicom")),
                ],
                data={"model_name": "medgemma_4b"},
            )

    assert response.status_code == 200, response.text
    report = response.json()
    assert report["study_metadata"]["available_views"] == ["right_cc", "left_mlo"]
    assert report["assessment"]["birads"] in {"0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"}
    assert report["report_id"]

    listed = client.get("/history").json()["reports"]
    assert any(item["id"] == report["report_id"] for item in listed)

    stored = client.get(f"/history/{report['report_id']}")
    assert stored.status_code == 200
    assert stored.json()["study_metadata"]["patient_id"] == "WEB1"

    assert client.delete(f"/history/{report['report_id']}").json()["deleted"] is True
    assert client.get(f"/history/{report['report_id']}").status_code == 404


def test_process_study_rejects_duplicate_views():
    with tempfile.TemporaryDirectory() as tmpdir:
        first = Path(tmpdir) / "a.dcm"
        second = Path(tmpdir) / "b.dcm"
        _make_dicom(first, view_position="CC", laterality="R")
        _make_dicom(second, view_position="CC", laterality="R")
        with first.open("rb") as f1, second.open("rb") as f2:
            response = client.post(
                "/process-study",
                files=[
                    ("dicom_files", ("a.dcm", f1, "application/dicom")),
                    ("dicom_files", ("b.dcm", f2, "application/dicom")),
                ],
            )
    assert response.status_code == 400
    assert "same view" in response.json()["detail"]


def test_history_rejects_path_traversal():
    response = client.get("/history/..%2F..%2Fconfigs%2Fmodels.yaml")
    assert response.status_code in (400, 404)


def test_sample_report_endpoint():
    response = client.get("/sample")
    assert response.status_code == 200
    assert response.json()["assessment"]["birads"] == "2"


def test_admin_artifacts_endpoint():
    response = client.get("/admin/artifacts")
    assert response.status_code == 200
    artifacts = response.json()["artifacts"]
    assert artifacts and all("label" in row and "exists" in row for row in artifacts)


def test_calibrate_rejects_bad_token():
    response = client.post("/calibrate", data={"dataset_name": "dmid", "admin_token": "wrong"})
    assert response.status_code == 403
