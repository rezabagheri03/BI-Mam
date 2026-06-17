"""Stage 1 DICOM loader with multi-resolution pipeline helpers."""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from pydicom import dcmread

from src.data.dataset_loader import DICOMLoader, StudyLoader
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class Stage1DICOMLoader:
    """Wrapper around DICOMLoader with Stage 1-specific metadata extraction."""

    @staticmethod
    def load_native_resolution(file_path: Path) -> Tuple[np.ndarray, Dict]:
        """Load DICOM at native resolution for patch extraction.

        Returns:
            (pixel_array, metadata) where metadata includes native dimensions
            and pixel spacing for physical-size calculations.
        """
        pixel_array, metadata = DICOMLoader.load(file_path)
        metadata["native_resolution"] = pixel_array.shape
        return pixel_array, metadata

    @staticmethod
    def load_study_for_stage1(patient_id: str, dataset_path: Path) -> Dict:
        """Load a complete study and annotate for Stage 1 processing.

        Adds stage1-specific keys like 'native_pixel_spacing' and 'view_keys'.
        """
        loader = StudyLoader(dataset_path)
        study = loader.load_study(patient_id)
        study["stage1_ready"] = True
        study["view_keys"] = [vk for vk in loader.VIEW_KEYS if vk in study.get("views", {})]
        return study
