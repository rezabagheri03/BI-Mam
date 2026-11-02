"""DICOM dataset loaders for BI-Mam."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pydicom
from pydicom import Dataset

from src.utils.dicom_utils import (
    apply_window_leveling,
    extract_pixel_spacing,
    normalize_to_grayscale_f32,
)


class DICOMLoader:
    """Loads a DICOM file and returns the pixel array with metadata."""

    @staticmethod
    def load(file_path: Path) -> Tuple[np.ndarray, Dict[str, any]]:
        """Load a DICOM file and return (pixel_array, metadata_dict).

        The pixel array is normalized to grayscale float32 in range [0, 1].
        DICOM window leveling is applied if window center/width are present.

        Args:
            file_path: Path to the DICOM file.

        Returns:
            Tuple of (pixel_array, metadata).

        Raises:
            ValueError: If pixel spacing metadata is missing.
        """
        ds = pydicom.dcmread(str(file_path))

        pixel_array = ds.pixel_array.astype(np.float32)

        # Apply rescale slope/intercept if present
        if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
            pixel_array = pixel_array * ds.RescaleSlope + ds.RescaleIntercept

        # Apply window leveling if present
        if hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
            wc = float(ds.WindowCenter) if not isinstance(ds.WindowCenter, list) else float(ds.WindowCenter[0])
            ww = float(ds.WindowWidth) if not isinstance(ds.WindowWidth, list) else float(ds.WindowWidth[0])
            pixel_array = apply_window_leveling(pixel_array, wc, ww)

        photometric = getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
        pixel_array = normalize_to_grayscale_f32(pixel_array, photometric)

        pixel_spacing = extract_pixel_spacing(ds)

        metadata = {
            "pixel_spacing": pixel_spacing,  # (row, col) in mm/pixel
            "view_position": getattr(ds, "ViewPosition", None),  # CC or MLO
            "image_laterality": getattr(ds, "ImageLaterality", None),  # L or R
            "study_date": getattr(ds, "StudyDate", None),
            "patient_id": getattr(ds, "PatientID", None),
            "image_dimensions": pixel_array.shape,
            "photometric_interpretation": photometric,
            "window_center": getattr(ds, "WindowCenter", None),
            "window_width": getattr(ds, "WindowWidth", None),
            "file_path": str(file_path),
        }

        return pixel_array, metadata


class StudyLoader:
    """Given a patient ID and dataset path, loads all available views."""

    VIEW_KEYS = ["right_cc", "left_cc", "right_mlo", "left_mlo"]

    def __init__(self, dataset_path: Path) -> None:
        self.dataset_path = Path(dataset_path)

    def load_study(self, patient_id: str) -> Dict[str, any]:
        """Load all available views for a patient.

        Returns a dictionary with:
            - views: dict keyed by view identifier (right_cc, left_cc, right_mlo, left_mlo)
            - absent_views: list of view identifiers not found
            - patient_id: patient ID
        """
        views = {}
        absent_views = []

        # Search for DICOM files matching patient_id in dataset_path
        search_paths = list(self.dataset_path.rglob("*.dcm")) + list(self.dataset_path.rglob("*.DCM"))
        
        # Use exact match or basename match to avoid P1 matching P10
        patient_files = []
        for p in search_paths:
            # Check if the filename (without extension) exactly matches patient_id
            # or if patient_id is in the parent directory path as a standalone directory name
            name = p.stem
            parts = p.parent.parts
            if name == patient_id or patient_id in parts:
                patient_files.append(p)
            # Also allow patient_id as a prefix of the filename followed by underscore or hyphen
            # but NOT as a prefix of a longer number (e.g., P1 should not match P10)
            elif name.startswith(patient_id + "_") or name.startswith(patient_id + "-"):
                patient_files.append(p)

        # Heuristic mapping from DICOM metadata to view keys
        for file_path in patient_files:
            try:
                _, meta = DICOMLoader.load(file_path)
                vp = meta.get("view_position")
                lat = meta.get("image_laterality")
                if vp is not None and lat is not None:
                    vp = str(vp).upper()
                    lat = str(lat).upper()
                    key = f"{lat.lower()}_{vp.lower()}"
                    if key in self.VIEW_KEYS:
                        views[key] = {"pixel_array": _, "metadata": meta}
            except Exception:
                continue

        # If no files found by metadata, try filename-based heuristics for DMID
        if not views:
            for file_path in patient_files:
                name = file_path.stem.lower()
                if "right" in name or "r_" in name or "_r" in name:
                    if "cc" in name:
                        views["right_cc"] = {"pixel_array": DICOMLoader.load(file_path)[0], "metadata": {"file_path": str(file_path)}}
                    elif "mlo" in name:
                        views["right_mlo"] = {"pixel_array": DICOMLoader.load(file_path)[0], "metadata": {"file_path": str(file_path)}}
                elif "left" in name or "l_" in name or "_l" in name:
                    if "cc" in name:
                        views["left_cc"] = {"pixel_array": DICOMLoader.load(file_path)[0], "metadata": {"file_path": str(file_path)}}
                    elif "mlo" in name:
                        views["left_mlo"] = {"pixel_array": DICOMLoader.load(file_path)[0], "metadata": {"file_path": str(file_path)}}

        for vk in self.VIEW_KEYS:
            if vk not in views:
                absent_views.append(vk)

        return {
            "views": views,
            "absent_views": absent_views,
            "patient_id": patient_id,
        }
