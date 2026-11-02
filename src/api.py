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

from src.data.dataset_loader import StudyLoader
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
    temp_path = None
    try:
        # Save uploaded file to designated data/temp directory (PHI must stay within data/)
        temp_dir = Path("data/temp")
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"tmp_{dicom_file.filename or 'upload'}.dcm"
        content = await dicom_file.read()
        
        # Validate file size (prevent malicious huge uploads)
        max_upload_bytes = 500 * 1024 * 1024  # 500 MB max per DICOM
        if len(content) > max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"DICOM file exceeds {max_upload_bytes} bytes limit")
        
        temp_path.write_bytes(content)

        # Validate DICOM
        try:
            ds = pydicom.dcmread(str(temp_path))
            patient_id = str(ds.PatientID) if hasattr(ds, "PatientID") else "unknown"
            # Determine view from DICOM metadata if available
            view_position = getattr(ds, "ViewPosition", None)
            image_laterality = getattr(ds, "ImageLaterality", None)
            if view_position and image_laterality:
                vp = str(view_position).upper()
                lat = str(image_laterality).upper()
                # DICOM ImageLaterality is "R"/"L", not "right"/"left"
                laterality = {"R": "right", "L": "left"}.get(lat, lat.lower())
                view_key = f"{laterality}_{vp.lower()}"
                if view_key not in StudyLoader.VIEW_KEYS:
                    view_key = None
            else:
                view_key = None

            if view_key is None:
                # Fallback: use filename hints
                name_lower = (dicom_file.filename or "").lower()
                if "cc" in name_lower and "right" in name_lower:
                    view_key = "right_cc"
                elif "cc" in name_lower and "left" in name_lower:
                    view_key = "left_cc"
                elif "mlo" in name_lower and "right" in name_lower:
                    view_key = "right_mlo"
                elif "mlo" in name_lower and "left" in name_lower:
                    view_key = "left_mlo"
                else:
                    view_key = "right_cc"  # Conservative default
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

        # Process study with the correct view key
        dicom_paths = {view_key: temp_path}
        output = pipeline.process_study(patient_id=patient_id, dicom_paths=dicom_paths, patient_metadata=meta)

        return JSONResponse(content=output.model_dump(mode="json"))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # PHI must not persist outside data/ beyond processing
        # Always clean up temp file, even if processing raised an exception
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception as cleanup_err:
                logger.error(f"Failed to delete temp DICOM file {temp_path}: {cleanup_err}")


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

    # Load validation predictions and labels
    try:
        from src.stage5.conformal_predictor import ClassConditionalConformal
        import numpy as np
        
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
        
        # Validate coverage
        coverage = cp.validate_coverage(val_probs, val_labels, dataset_name=dataset_name)
        
        return {
            "status": "calibration_complete",
            "dataset": dataset_name,
            "calibration_path": str(cal_path),
            "overall_coverage": coverage.get("overall_coverage"),
            "per_class_coverage": coverage.get("per_class_coverage"),
            "flagged_classes": coverage.get("flagged_classes"),
        }
    except Exception as e:
        logger.error(f"Calibration error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Calibration failed: {e}")
