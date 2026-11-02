"""Stage 1: Multi-Resolution DICOM Pipeline.

Pass 1 — Global Assessment: compose available views into a 512×512 composite image.
Pass 2 — High-Resolution Patch Analysis: extract 40mm physical patches at native resolution.
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_PIXEL_SPACING = 0.085  # mm/pixel (fallback)


class MultiResolutionMammoPipeline:
    """Two-pass multi-resolution pipeline for mammography analysis."""

    def __init__(self, composite_size: int = 512, patch_size_mm: float = 40.0) -> None:
        self.composite_size = composite_size
        self.patch_size_mm = patch_size_mm

    def create_composite(self, views_dict: Dict[str, Dict[str, any]], size: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """Compose available views into a composite image.

        For 4 views: arrange as 2×2 grid (top row: CC views, bottom row: MLO views).
        For 2 views: arrange side by side.
        For 1 view: use single view resized to target size.

        Args:
            views_dict: Dictionary from StudyLoader with 'pixel_array' per view.
            size: Target composite size (default self.composite_size).

        Returns:
            (composite_image, metadata)
        """
        if size is None:
            size = self.composite_size

        views = views_dict.get("views", views_dict)
        available = [k for k in views if k in views and "pixel_array" in views[k]]

        if len(available) == 4:
            # 2×2 grid: top = CC (left, right), bottom = MLO (left, right)
            # Radiological convention: left breast on viewer's right side.
            top_left = views["left_cc"]["pixel_array"]
            top_right = views["right_cc"]["pixel_array"]
            bottom_left = views["left_mlo"]["pixel_array"]
            bottom_right = views["right_mlo"]["pixel_array"]

            def resize_to(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
                if img.shape[0] == target_h and img.shape[1] == target_w:
                    return img
                return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

            half = size // 2
            top_left = resize_to(top_left, half, half)
            top_right = resize_to(top_right, half, half)
            bottom_left = resize_to(bottom_left, half, half)
            bottom_right = resize_to(bottom_right, half, half)

            composite = np.zeros((size, size), dtype=np.float32)
            composite[:half, :half] = top_left
            composite[:half, half:] = top_right
            composite[half:, :half] = bottom_left
            composite[half:, half:] = bottom_right

            metadata = {
                "n_views": 4,
                "layout": "2x2",
                "view_order": ["left_cc", "right_cc", "left_mlo", "right_mlo"],
            }
        elif len(available) == 2:
            # Side by side
            imgs = [views[k]["pixel_array"] for k in available]
            h = size
            w = size // 2
            resized = [cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR) for img in imgs]
            composite = np.concatenate(resized, axis=1)
            metadata = {
                "n_views": 2,
                "layout": "horizontal",
                "views": available,
            }
        elif len(available) == 1:
            img = views[available[0]]["pixel_array"]
            composite = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
            metadata = {
                "n_views": 1,
                "layout": "single",
                "view": available[0],
            }
        else:
            composite = np.zeros((size, size), dtype=np.float32)
            metadata = {
                "n_views": 0,
                "layout": "empty",
                "views": [],
            }

        metadata["composited_size"] = size
        return composite, metadata

    def extract_roi_patch(
        self,
        image: np.ndarray,
        center_relative: Tuple[float, float],
        patch_size_mm: float,
        pixel_spacing: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """Extract a physically-sized patch from a native-resolution image.

        Uses pixel spacing from DICOM metadata to compute patch size in pixels.
        If pixel spacing is not available, uses DEFAULT_PIXEL_SPACING and flags it.

        Lanczos interpolation is used for resizing to 512×512 to minimize aliasing
        for upscaling, preserving high-frequency information (microcalcification edges).

        Args:
            image: 2D numpy array (native resolution).
            center_relative: (x, y) coordinates as fractions [0,1].
            patch_size_mm: Physical patch size in mm (default 40mm).
            pixel_spacing: (row_spacing, col_spacing) in mm/pixel, or None.

        Returns:
            (patch_array, metadata)
        """
        h, w = image.shape
        cx = int(center_relative[0] * w)
        cy = int(center_relative[1] * h)

        if pixel_spacing is not None:
            row_spacing, col_spacing = pixel_spacing
            patch_h_pixels = int(patch_size_mm / row_spacing)
            patch_w_pixels = int(patch_size_mm / col_spacing)
            used_fallback = False
        else:
            patch_h_pixels = int(patch_size_mm / DEFAULT_PIXEL_SPACING)
            patch_w_pixels = int(patch_size_mm / DEFAULT_PIXEL_SPACING)
            used_fallback = True

        # Clip to boundaries
        half_h = patch_h_pixels // 2
        half_w = patch_w_pixels // 2
        y1 = max(0, cy - half_h)
        y2 = min(h, cy + half_h)
        x1 = max(0, cx - half_w)
        x2 = min(w, cx + half_w)

        patch = image[y1:y2, x1:x2]

        # Resize to 512×512 using Lanczos interpolation
        patch_resized = cv2.resize(patch, (512, 512), interpolation=cv2.INTER_LANCZOS4)

        metadata = {
            "center_relative": center_relative,
            "center_pixels": (cx, cy),
            "patch_size_mm": patch_size_mm,
            "patch_size_pixels": (patch_h_pixels, patch_w_pixels),
            "extracted_size": patch.shape,
            "resized_to": (512, 512),
            "pixel_spacing_used": pixel_spacing if not used_fallback else (DEFAULT_PIXEL_SPACING, DEFAULT_PIXEL_SPACING),
            "pixel_spacing_fallback": used_fallback,
        }
        return patch_resized, metadata

    def synthesize_reports(
        self,
        global_report: Dict,
        patch_reports: List[Dict],
        patient_metadata: Dict,
    ) -> Dict:
        """Merge global and patch findings into a single structured finding dictionary.

        Patch findings take precedence over global findings for morphological detail.

        Args:
            global_report: Global assessment findings.
            patch_reports: List of patch-level findings.
            patient_metadata: Patient-level metadata.

        Returns:
            Merged findings dictionary for Stage 2 prompt construction.
        """
        merged = {
            "patient_id": patient_metadata.get("patient_id"),
            "global_findings": global_report.get("candidate_regions", []),
            "patch_findings": patch_reports,
            "morphology_source": "patch_precedence",
            "n_patches": len(patch_reports),
        }
        return merged

    def run_pass1(self, views_dict: Dict[str, any], vlm_client: Optional[Any] = None, model_name: Optional[str] = None) -> Dict:
        """Run Pass 1 — Global Assessment.

        Returns a global report with candidate regions.
        If vlm_client is provided, calls the VLM with the composite image and
        the global_assessment prompt to identify candidate regions.
        """
        composite, meta = self.create_composite(views_dict)
        
        candidate_regions = []
        if vlm_client is not None and model_name is not None:
            try:
                from src.stage2.dynamic_prompt_selector import DynamicPromptSelector
                selector = DynamicPromptSelector()
                prompt = selector.get_prompt("global_assessment")
                
                # Call VLM with composite image
                response = vlm_client.generate_report(prompt, [composite], model_name=model_name)
                
                # Try to parse JSON array of candidate regions from response
                import json
                import re
                match = re.search(r'\[.*\]', response, re.DOTALL)
                if match:
                    try:
                        candidate_regions = json.loads(match.group(0))
                    except json.JSONDecodeError:
                        logger.warning("Could not parse candidate regions JSON from VLM response")
            except Exception as e:
                logger.warning(f"VLM global assessment failed in Pass 1: {e}")
        
        return {
            "composite_image": composite,
            "composite_metadata": meta,
            "candidate_regions": candidate_regions,
        }

    def run_pass2(
        self,
        views_dict: Dict[str, any],
        candidate_regions: List[Dict],
    ) -> List[Dict]:
        """Run Pass 2 — High-Resolution Patch Analysis.

        For each candidate region, extract the native-resolution patch and return metadata.
        """
        views = views_dict.get("views", views_dict)
        patch_reports = []
        for region in candidate_regions:
            view_name = region.get("view")
            if view_name not in views:
                continue
            view_data = views[view_name]
            image = view_data.get("pixel_array")
            if image is None:
                continue
            meta = view_data.get("metadata", {})
            pixel_spacing = meta.get("pixel_spacing")
            center = region.get("approximate_location", (0.5, 0.5))
            patch, patch_meta = self.extract_roi_patch(image, center, self.patch_size_mm, pixel_spacing)
            patch_reports.append({
                "patch_image": patch,
                "patch_metadata": patch_meta,
                "region_info": region,
            })
        return patch_reports
