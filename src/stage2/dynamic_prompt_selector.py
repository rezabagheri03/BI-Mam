"""Stage 2: Dynamic Prompt Selector.

Detects image geometry from DICOM metadata, dataset heuristics, or aspect ratio fallback.
Loads the corresponding prompt template from YAML.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

GEOMETRY_CODES = [
    "four_view_composite",
    "single_view_mlo_right",
    "single_view_mlo_left",
    "single_view_cc_right",
    "single_view_cc_left",
    "bilateral_cc",
    "bilateral_mlo",
]


class DynamicPromptSelector:
    """Selects the appropriate prompt template based on image geometry."""

    def __init__(self, prompts_dir: Path = Path("configs/prompts")) -> None:
        self.prompts_dir = Path(prompts_dir)
        self._cache: Dict[str, str] = {}

    def _load_template(self, geometry_code: str) -> str:
        """Load prompt template YAML for a geometry code."""
        if geometry_code not in GEOMETRY_CODES:
            raise ValueError(f"Unknown geometry code: {geometry_code}")
        if geometry_code not in self._cache:
            path = self.prompts_dir / f"{geometry_code}.yaml"
            if not path.exists():
                raise FileNotFoundError(f"Prompt template not found: {path}")
            with open(path) as f:
                data = yaml.safe_load(f)
            self._cache[geometry_code] = data.get("template", "")
        return self._cache[geometry_code]

    def detect_geometry(
        self,
        image_path: Optional[Path] = None,
        dataset_name: Optional[str] = None,
        dicom_metadata: Optional[Dict] = None,
        image_array: Optional[Any] = None,
    ) -> Tuple[str, str]:
        """Detect image geometry using three-priority logic.

        Returns:
            (geometry_code, detection_confidence)
            detection_confidence is one of: 'dicom_metadata', 'dataset_heuristic', 'aspect_ratio_fallback'.
        """
        # Priority 1: DICOM metadata
        if dicom_metadata is not None:
            vp = dicom_metadata.get("view_position")
            lat = dicom_metadata.get("image_laterality")
            if vp is not None and lat is not None:
                vp = str(vp).upper()
                lat = str(lat).upper()
                if vp in ("CC", "MLO") and lat in ("L", "R"):
                    lat_name = "left" if lat == "L" else "right"
                    code = f"single_view_{vp.lower()}_{lat_name}"
                    if code in GEOMETRY_CODES:
                        return code, "dicom_metadata"

            # If we have multiple views indicated in metadata, we might infer composite
            n_views = dicom_metadata.get("n_views", 1)
            if n_views == 4:
                return "four_view_composite", "dicom_metadata"
            if n_views == 2:
                views = dicom_metadata.get("views", [])
                if all("CC" in str(v).upper() for v in views):
                    return "bilateral_cc", "dicom_metadata"
                if all("MLO" in str(v).upper() for v in views):
                    return "bilateral_mlo", "dicom_metadata"

        # Priority 2: Dataset heuristics
        if dataset_name is not None:
            ds_name = str(dataset_name).lower()
            if "vindr" in ds_name or "vin" in ds_name:
                return "four_view_composite", "dataset_heuristic"
            if "dmid" in ds_name:
                # DMID typically single-view; try filename parsing if available
                if image_path is not None:
                    name = image_path.stem.lower()
                    if "mlo" in name:
                        if "right" in name or "r_" in name:
                            return "single_view_mlo_right", "dataset_heuristic"
                        if "left" in name or "l_" in name:
                            return "single_view_mlo_left", "dataset_heuristic"
                    if "cc" in name:
                        if "right" in name or "r_" in name:
                            return "single_view_cc_right", "dataset_heuristic"
                        if "left" in name or "l_" in name:
                            return "single_view_cc_left", "dataset_heuristic"
                return "single_view_mlo_right", "dataset_heuristic"  # conservative default

        # Priority 3: Aspect ratio fallback (unreliable, flagged)
        if image_array is not None and hasattr(image_array, "shape"):
            h, w = image_array.shape[:2]
            aspect = w / h if h > 0 else 1.0
            # Typical mammography aspect ratios: MLO ~ portrait (h > w), CC ~ square-ish
            if aspect < 0.8:
                return "single_view_mlo_right", "aspect_ratio_fallback"
            else:
                return "single_view_cc_right", "aspect_ratio_fallback"

        # Ultimate fallback
        return "four_view_composite", "aspect_ratio_fallback"

    def detect_geometry_from_study(self, study: Dict[str, Any]) -> Tuple[str, str]:
        """Detect geometry from a complete study dictionary (all views).
        
        This is the correct method to use in the pipeline, as it examines all available views
        rather than just one DICOM metadata record.
        
        Returns:
            (geometry_code, detection_confidence)
        """
        views = study.get("views", {})
        available_views = list(views.keys())
        
        if len(available_views) == 4:
            return "four_view_composite", "dicom_metadata"
        elif len(available_views) == 2:
            if all("cc" in v for v in available_views):
                return "bilateral_cc", "dicom_metadata"
            if all("mlo" in v for v in available_views):
                return "bilateral_mlo", "dicom_metadata"
            # Mixed 2-view: return single view for the first one (conservative)
            return available_views[0], "dicom_metadata"
        elif len(available_views) == 1:
            view = available_views[0]
            if view in GEOMETRY_CODES:
                return view, "dicom_metadata"
            # Fallback mapping
            if "cc" in view and "right" in view:
                return "single_view_cc_right", "dicom_metadata"
            if "cc" in view and "left" in view:
                return "single_view_cc_left", "dicom_metadata"
            if "mlo" in view and "right" in view:
                return "single_view_mlo_right", "dicom_metadata"
            if "mlo" in view and "left" in view:
                return "single_view_mlo_left", "dicom_metadata"
        
        # Dataset heuristic fallback
        dataset_name = study.get("dataset_name", "")
        if dataset_name and "vindr" in str(dataset_name).lower():
            return "four_view_composite", "dataset_heuristic"
        
        return "four_view_composite", "aspect_ratio_fallback"

    def get_prompt(self, geometry_code: str) -> str:
        """Load and return the prompt template for the given geometry code."""
        return self._load_template(geometry_code)
