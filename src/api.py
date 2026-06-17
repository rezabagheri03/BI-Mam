"""BI-Mam FastAPI REST API.

PHI PROTECTION: No patient data leaves this server. All processing is local.
"""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pydicom
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Depends
from fastapi.responses import JSONResponse

from src.models.model_registry import ModelRegistry
from src.pipeline import BIMamPipeline
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

app = FastAPI(title="BI-Mam API", version="1.0.0")

# Global pipeline cache (simple in-memory)
_pipeline_cache: Dict[str, BIMamPipeline] = {}


async def _load_pipeline(model_name: Optional[str] = None) -> BIMamPipeline:
    """Load or retrieve cached pipeline."""
    key = model_name or "default"
    if key not in _pipeline_cache:
        _pipeline_cache[key] = BIMamPipeline(
            model_name=model_name or "medgemma_4b",
            dataset_name="vindr_mammo",
        )
    return _pipeline_cache[key]


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Return service health status and model availability."""
    registry = ModelRegistry()
    status = registry.check_status()
    available = registry.get_available_models()
    return {
        "status": "healthy",
        "available_models": available,
        "model_status": status,
    }


@app.get("/models")
async def list_models() -> Dict[str, Any]:
    """Return available models and their current status."""
    registry = ModelRegistry()
    status = registry.check_status()
    return {
        "models": registry.list_models(),
        "status": status,
    }


@app.post("/process")
async def process_study(
    dicom_file: UploadFile = File(...),
    patient_metadata: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
) -> JSONResponse:
    """Accept a DICOM file and return a validated BIMamOutput JSON.

    PHI PROTECTION: No patient data leaves this server. All processing is local.
    """
    try:
        # Save uploaded file to designated data/temp directory (PHI must stay within data/)
        temp_dir = Path("data/temp")
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"tmp_{dicom_file.filename or 'upload'}.dcm"
        content = await dicom_file.read()
        temp_path.write_bytes(content)

        # Validate DICOM
        try:
            ds = pydicom.dcmread(str(temp_path))
            patient_id = str(ds.PatientID) if hasattr(ds, "PatientID") else "unknown"
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid DICOM file: {e}")

        # Parse patient metadata JSON if provided
        meta = {}
        if patient_metadata:
            try:
                meta = json.loads(patient_metadata)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid JSON in patient_metadata")

        # Load pipeline
        pipeline = await _load_pipeline(model_name)

        # Process study
        # Note: pipeline expects a study with multiple views; for single uploaded DICOM,
        # we construct a simple single-view study
        dicom_paths = {"single_view": temp_path}
        output = pipeline.process_study(patient_id=patient_id, dicom_paths=dicom_paths, patient_metadata=meta)

        # Clean up temp file (PHI must not persist outside data/ beyond processing)
        temp_path.unlink(missing_ok=True)

        return JSONResponse(content=output.model_dump(mode="json"))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/calibrate")
async def calibrate(
    dataset_name: str = Form(...),
    admin_token: str = Form(...),
) -> Dict[str, Any]:
    """Admin endpoint to trigger conformal calibration on validation set.

    Requires admin_token for authentication.
    """
    # Simple token check (in production, use proper OAuth2 or similar)
    import os
    expected_token = os.getenv("API_ADMIN_TOKEN", "change-me-in-production")
    if admin_token != expected_token:
        raise HTTPException(status_code=403, detail="Invalid admin token")

    # Placeholder: in a real implementation, this would load the validation set,
    # run model predictions, and call ClassConditionalConformal.calibrate()
    return {
        "status": "calibration_triggered",
        "dataset": dataset_name,
        "note": "Calibration implementation is a placeholder; actual calibration requires running model inference on validation set.",
    }
