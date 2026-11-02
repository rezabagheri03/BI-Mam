"""BI-Mam FastAPI application: REST API + local web workspace.

PHI PROTECTION: No patient data leaves this server. All processing is local.
"""

import base64
import io
import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pydicom
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool

from src import history
from src.data.dataset_loader import StudyLoader
from src.models.model_registry import ModelRegistry
from src.pipeline import BIMamPipeline
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
TEMP_DIR = Path("data/temp")
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_VIEWS = len(StudyLoader.VIEW_KEYS)

app = FastAPI(title="BI-Mam API", version="1.1.0")
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")

_pipeline_cache: Dict[str, BIMamPipeline] = {}


async def _load_pipeline(model_name: Optional[str] = None) -> BIMamPipeline:
    key = model_name or "default"
    if key not in _pipeline_cache:
        _pipeline_cache[key] = BIMamPipeline(
            model_name=model_name or "medgemma_4b",
            dataset_name="vindr_mammo",
        )
    return _pipeline_cache[key]


async def _store_upload(upload: UploadFile) -> Path:
    """Stream an upload into data/temp (PHI stays under data/) and return its path."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    path = TEMP_DIR / f"upload_{uuid.uuid4().hex}.dcm"
    total = 0
    with path.open("wb") as out:
        while chunk := await upload.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                out.close()
                path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"DICOM file exceeds {MAX_UPLOAD_BYTES} bytes limit",
                )
            out.write(chunk)
    if total == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    return path


def _read_dicom(path: Path) -> pydicom.Dataset:
    try:
        return pydicom.dcmread(str(path))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid DICOM file: {e}")


def detect_view(ds: pydicom.Dataset, filename: Optional[str]) -> str:
    """Map DICOM metadata (or filename hints) to a StudyLoader view key."""
    view_position = getattr(ds, "ViewPosition", None)
    image_laterality = getattr(ds, "ImageLaterality", None)
    if view_position and image_laterality:
        lat = str(image_laterality).upper()
        # DICOM ImageLaterality is "R"/"L", not "right"/"left"
        laterality = {"R": "right", "L": "left"}.get(lat, lat.lower())
        candidate = f"{laterality}_{str(view_position).lower()}"
        if candidate in StudyLoader.VIEW_KEYS:
            return candidate

    name = (filename or "").lower()
    for view in StudyLoader.VIEW_KEYS:
        side, projection = view.split("_")
        if side in name and projection in name:
            return view
    return "right_cc"  # conservative default


def _render_preview(ds: pydicom.Dataset, max_side: int = 512) -> str:
    """Return a windowed PNG preview as base64."""
    arr = ds.pixel_array.astype(np.float32)
    low, high = np.percentile(arr, [0.5, 99.5])
    if high <= low:
        low, high = float(arr.min()), float(arr.max()) or 1.0
    scaled = np.clip((arr - low) / (high - low), 0.0, 1.0) * 255.0
    image = Image.fromarray(scaled.astype(np.uint8))
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _parse_json_field(value: Optional[str], field: str) -> Any:
    if value in (None, ""):
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail=f"Invalid JSON in {field}")


def _finalize(output: Any) -> Dict[str, Any]:
    """Serialize, persist to history, and annotate the report id."""
    payload = output.model_dump(mode="json")
    payload["report_id"] = history.save_report(payload)
    return payload


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    registry = ModelRegistry()
    # Registry probing talks to Ollama with a blocking HTTP client; keep it off the event loop.
    status = await run_in_threadpool(registry.check_status)
    return {
        "status": "healthy",
        "available_models": [name for name, info in status.items() if info.get("ollama_available")],
        "model_status": status,
        "max_views": MAX_VIEWS,
    }


@app.get("/models")
async def list_models() -> Dict[str, Any]:
    registry = ModelRegistry()
    status = await run_in_threadpool(registry.check_status)
    return {"models": registry.list_models(), "status": status}


@app.post("/preview")
async def preview(dicom_file: UploadFile = File(...)) -> Dict[str, Any]:
    """Detect the view and render a thumbnail for a single DICOM, without saving it."""
    path = await _store_upload(dicom_file)
    try:
        ds = await run_in_threadpool(_read_dicom, path)
        try:
            png = await run_in_threadpool(_render_preview, ds)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not read pixel data: {e}")
        return {
            "view_key": detect_view(ds, dicom_file.filename),
            "patient_id": str(getattr(ds, "PatientID", "unknown")),
            "study_date": str(getattr(ds, "StudyDate", "")) or None,
            "width": int(ds.Columns) if hasattr(ds, "Columns") else None,
            "height": int(ds.Rows) if hasattr(ds, "Rows") else None,
            "png_base64": png,
        }
    finally:
        path.unlink(missing_ok=True)


async def _save_study_uploads(
    files: List[UploadFile],
    view_keys_json: Optional[str],
    patient_metadata_json: Optional[str],
    model_name: Optional[str],
) -> Dict[str, Any]:
    """Validate uploads, detect views, and run the pipeline once for the whole study."""
    if not files:
        raise HTTPException(status_code=400, detail="No DICOM files uploaded")
    if len(files) > MAX_VIEWS:
        raise HTTPException(status_code=400, detail=f"At most {MAX_VIEWS} views per study")

    overrides = _parse_json_field(view_keys_json, "view_keys")
    if overrides is not None:
        if not isinstance(overrides, list) or len(overrides) != len(files):
            raise HTTPException(status_code=400, detail="view_keys must be a list matching the files")
        invalid = [key for key in overrides if key not in StudyLoader.VIEW_KEYS]
        if invalid:
            raise HTTPException(status_code=400, detail=f"Invalid view keys: {invalid}")

    meta = _parse_json_field(patient_metadata_json, "patient_metadata") or {}
    saved: List[Path] = []
    try:
        dicom_paths: Dict[str, Path] = {}
        patient_id = "unknown"
        for index, upload in enumerate(files):
            path = await _store_upload(upload)
            saved.append(path)
            ds = await run_in_threadpool(_read_dicom, path)
            if index == 0:
                patient_id = str(getattr(ds, "PatientID", "unknown"))
            view_key = overrides[index] if overrides is not None else detect_view(ds, upload.filename)
            if view_key in dicom_paths:
                raise HTTPException(
                    status_code=400,
                    detail=f"Two uploads map to the same view '{view_key}'. Choose views manually.",
                )
            dicom_paths[view_key] = path

        pipeline = await _load_pipeline(model_name)
        output = await run_in_threadpool(
            pipeline.process_study,
            patient_id=patient_id,
            dicom_paths=dicom_paths,
            patient_metadata=meta,
        )
        return _finalize(output)
    finally:
        for path in saved:
            path.unlink(missing_ok=True)


@app.post("/process")
async def process_single(
    dicom_file: UploadFile = File(...),
    patient_metadata: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
) -> JSONResponse:
    """Accept a single DICOM view and return a validated BIMamOutput report."""
    path = await _store_upload(dicom_file)
    try:
        ds = _read_dicom(path)
        patient_id = str(getattr(ds, "PatientID", "unknown"))
        view_key = detect_view(ds, dicom_file.filename)
        meta = _parse_json_field(patient_metadata, "patient_metadata") or {}
        pipeline = await _load_pipeline(model_name)
        output = await run_in_threadpool(
            pipeline.process_study,
            patient_id=patient_id,
            dicom_paths={view_key: path},
            patient_metadata=meta,
        )
        return JSONResponse(content=_finalize(output))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        path.unlink(missing_ok=True)


@app.post("/process-study")
async def process_study(
    dicom_files: List[UploadFile] = File(...),
    view_keys: Optional[str] = Form(None),
    patient_metadata: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
) -> JSONResponse:
    """Accept 1-4 DICOM views and return one report for the whole study."""
    try:
        return JSONResponse(
            content=await _save_study_uploads(dicom_files, view_keys, patient_metadata, model_name)
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Study processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history")
async def get_history() -> Dict[str, Any]:
    return {"reports": history.list_reports()}


@app.get("/history/{report_id}")
async def get_history_item(report_id: str) -> Dict[str, Any]:
    report = history.load_report(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


@app.delete("/history/{report_id}")
async def delete_history_item(report_id: str) -> Dict[str, Any]:
    if not history.delete_report(report_id):
        raise HTTPException(status_code=404, detail="Report not found")
    return {"deleted": True, "id": report_id}


@app.get("/sample")
async def sample_report() -> Dict[str, Any]:
    """Example report for demos when no images are available."""
    path = REPO_ROOT / "tests" / "fixtures" / "sample_outputs" / "sample_valid_output.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Sample report not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    return next(iter(data.values()))


@app.get("/admin/artifacts")
async def admin_artifacts() -> Dict[str, Any]:
    """Report which offline artifacts (splits, index, calibration, checkpoints) exist."""
    patterns = [
        ("Patient splits", "data/splits/*_splits.json"),
        ("Conformal calibration", "data/splits/*_conformal.json"),
        ("DMID label audit", "data/audits/*.csv"),
        ("RAG index", "data/embeddings/*_index/index.faiss"),
        ("Probe checkpoints", "src/stage3/checkpoints/*.pth"),
        ("MLflow database", "mlflow/mlflow.db"),
    ]
    rows = []
    for label, pattern in patterns:
        matches = sorted(REPO_ROOT.glob(pattern))
        if not matches:
            rows.append({"label": label, "path": pattern, "exists": False})
            continue
        for match in matches:
            rows.append(
                {
                    "label": label,
                    "path": str(match.relative_to(REPO_ROOT)),
                    "exists": True,
                    "size_bytes": match.stat().st_size,
                    "modified": match.stat().st_mtime,
                }
            )
    return {"artifacts": rows}


@app.post("/calibrate")
async def calibrate(
    dataset_name: str = Form(...),
    admin_token: str = Form(...),
) -> Dict[str, Any]:
    """Admin endpoint to trigger conformal calibration on validation set."""
    expected_token = os.getenv("API_ADMIN_TOKEN", "change-me-in-production")
    if admin_token != expected_token:
        raise HTTPException(status_code=403, detail="Invalid admin token")

    try:
        return await run_in_threadpool(_run_calibration, dataset_name)
    except Exception as e:
        logger.error(f"Calibration error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Calibration failed: {e}")


def _run_calibration(dataset_name: str) -> Dict[str, Any]:
    import numpy as np

    from src.stage5.conformal_predictor import ClassConditionalConformal

    val_file = Path(f"data/evaluation/{dataset_name}_val_predictions.npz")
    if not val_file.exists():
        return {
            "status": "error",
            "message": f"Validation predictions not found: {val_file}. Run evaluation on validation set first.",
        }

    val_data = np.load(val_file)
    val_probs = val_data["probs"]
    val_labels = val_data["labels"]

    cp = ClassConditionalConformal()
    cp.calibrate(val_probs, val_labels, dataset_name=dataset_name)

    cal_path = Path(f"data/splits/{dataset_name}_conformal.json")
    cp.save(cal_path)
    coverage = cp.validate_coverage(val_probs, val_labels, dataset_name=dataset_name)

    return {
        "status": "calibration_complete",
        "dataset": dataset_name,
        "calibration_path": str(cal_path),
        "overall_coverage": coverage.get("overall_coverage"),
        "per_class_coverage": coverage.get("per_class_coverage"),
        "flagged_classes": coverage.get("flagged_classes"),
    }
