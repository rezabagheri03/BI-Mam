"""DICOM utilities and synthetic artifact generation for BI-Mam.

Synthetic artifacts approximate but do not perfectly replicate real acquisition failures.
The quality assessor trained on these artifacts requires validation on real rejected
acquisitions before clinical deployment.
"""

import warnings
from typing import Tuple

import cv2
import numpy as np
from pydicom import Dataset


def normalize_to_grayscale_f32(pixel_array: np.ndarray, photometric_interpretation: str) -> np.ndarray:
    """Normalize DICOM pixel array to grayscale float32 in [0, 1].

    Handles MONOCHROME1 (inverts so bright = tissue) and MONOCHROME2.
    Also handles RGB by converting to grayscale via averaging.
    """
    arr = pixel_array.astype(np.float32)

    if photometric_interpretation == "MONOCHROME1":
        # Invert: in MONOCHROME1, low values are bright (tissue)
        arr = arr.max() - arr
    elif photometric_interpretation == "MONOCHROME2":
        pass  # high values are bright
    elif photometric_interpretation in ("RGB", "PALETTE COLOR"):
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = np.mean(arr, axis=-1)
        else:
            raise ValueError(f"Unexpected RGB array shape: {arr.shape}")
    else:
        warnings.warn(f"Unknown PhotometricInterpretation: {photometric_interpretation}. Treating as-is.")

    # Normalize to [0, 1]
    min_val = arr.min()
    max_val = arr.max()
    if max_val > min_val:
        arr = (arr - min_val) / (max_val - min_val)
    else:
        arr = np.zeros_like(arr)

    return arr


def apply_window_leveling(pixel_array: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    """Apply DICOM window center/width leveling."""
    min_val = window_center - window_width / 2
    max_val = window_center + window_width / 2
    arr = (pixel_array - min_val) / (max_val - min_val)
    arr = np.clip(arr, 0.0, 1.0)
    return arr.astype(np.float32)


def extract_pixel_spacing(ds: Dataset) -> Tuple[float, float]:
    """Extract pixel spacing from DICOM metadata.

    Returns (row_spacing, col_spacing) in mm/pixel.
    Raises ValueError if pixel spacing is missing.
    """
    if hasattr(ds, "PixelSpacing") and ds.PixelSpacing is not None:
        return float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])
    if hasattr(ds, "ImagerPixelSpacing") and ds.ImagerPixelSpacing is not None:
        return float(ds.ImagerPixelSpacing[0]), float(ds.ImagerPixelSpacing[1])
    if hasattr(ds, "NominalScannedPixelSpacing") and ds.NominalScannedPixelSpacing is not None:
        return float(ds.NominalScannedPixelSpacing[0]), float(ds.NominalScannedPixelSpacing[1])
    raise ValueError("Pixel spacing metadata is missing from DICOM. This is required for the multi-resolution pipeline.")


# ---------------------------------------------------------------------------
# Synthetic artifact generators for training the Stage 0A quality assessor
# ---------------------------------------------------------------------------

def apply_gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Apply Gaussian blur with given sigma (pixels)."""
    ksize = int(2 * np.ceil(4 * sigma) + 1)
    return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def apply_motion_blur(image: np.ndarray, angle: float, length: int) -> np.ndarray:
    """Apply directional motion blur.

    Args:
        image: 2D numpy array in [0, 1]
        angle: Direction in degrees (0 = horizontal)
        length: Kernel length in pixels
    """
    size = max(1, int(length))
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    angle_rad = np.deg2rad(angle)
    dx = np.cos(angle_rad)
    dy = np.sin(angle_rad)

    for i in range(size):
        x = int(center + (i - center) * dx)
        y = int(center + (i - center) * dy)
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0

    if kernel.sum() > 0:
        kernel /= kernel.sum()

    blurred = cv2.filter2D(image, -1, kernel)
    return np.clip(blurred, 0.0, 1.0).astype(np.float32)


def apply_positioning_error(image: np.ndarray, mask_ratio: float = 0.20) -> np.ndarray:
    """Mask image edges with black to simulate positioning error.

    Args:
        image: 2D numpy array
        mask_ratio: Fraction of image dimension to mask from each edge (0.15–0.25)
    """
    h, w = image.shape
    top = int(h * np.random.uniform(0.0, mask_ratio))
    bottom = int(h * np.random.uniform(0.0, mask_ratio))
    left = int(w * np.random.uniform(0.0, mask_ratio))
    right = int(w * np.random.uniform(0.0, mask_ratio))

    out = image.copy()
    out[:top, :] = 0.0
    out[-bottom:, :] = 0.0
    out[:, :left] = 0.0
    out[:, -right:] = 0.0
    return out


def apply_exposure_error(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma compression to simulate under-exposure.

    Args:
        gamma: Gamma value < 1.0 darkens the image (under-exposure)
    """
    return np.power(np.clip(image, 0.0, 1.0), gamma).astype(np.float32)


def random_artifact(image: np.ndarray) -> Tuple[np.ndarray, str]:
    """Randomly apply one synthetic artifact and return (augmented_image, label).

    Labels: 'blur', 'position_error', 'exposure_error', 'adequate' (no-op).

    Uses clinically-informed non-uniform parameter distributions (Solution #15C):
    - Gaussian blur: beta distribution centered on moderate blur (sigma 4-8)
    - Motion blur: angles concentrated at 30-45 degrees (most common patient movement)
    - Positioning error: mask ratio concentrated at 18-22% (typical missed tissue)
    - Exposure error: gamma concentrated at 0.35-0.45 (typical underexposure)
    """
    choice = np.random.choice(["blur", "position_error", "exposure_error", "adequate"], p=[0.3, 0.25, 0.25, 0.2])

    if choice == "blur":
        subtype = np.random.choice(["gaussian", "motion"])
        if subtype == "gaussian":
            # Non-uniform: beta distribution centered on moderate blur (Solution #15C)
            # Beta(2,5) skews toward lower sigma, Beta(5,2) toward higher
            # Mix: 60% moderate (sigma 4-8), 40% severe (sigma 6-10)
            if np.random.random() < 0.6:
                sigma = float(np.clip(np.random.beta(2, 5) * 10 + 3, 3.0, 8.0))
            else:
                sigma = float(np.clip(np.random.beta(5, 2) * 8 + 4, 4.0, 10.0))
            return apply_gaussian_blur(image, sigma), "blur"
        else:
            # Non-uniform: motion blur angles concentrated at 30-45 degrees (Solution #15C)
            # This matches the most common patient movement direction in mammography
            if np.random.random() < 0.7:
                angle = float(np.clip(np.random.normal(37.5, 5), 15, 45))
            else:
                angle = float(np.random.uniform(15, 45))
            length = int(np.clip(np.random.normal(20, 5), 10, 30))
            return apply_motion_blur(image, angle, length), "blur"
    elif choice == "position_error":
        # Non-uniform: mask ratio concentrated at 18-22% (Solution #15C)
        # Typical missed tissue at edges in clinical practice
        mask_ratio = float(np.clip(np.random.normal(0.20, 0.02), 0.15, 0.25))
        return apply_positioning_error(image, mask_ratio), "position_error"
    elif choice == "exposure_error":
        # Non-uniform: gamma concentrated at 0.35-0.45 (Solution #15C)
        # Typical underexposure range in rejected mammograms
        if np.random.random() < 0.7:
            gamma = float(np.clip(np.random.normal(0.40, 0.03), 0.30, 0.50))
        else:
            gamma = float(np.random.uniform(0.30, 0.50))
        return apply_exposure_error(image, gamma), "exposure_error"
    else:
        return image.copy(), "adequate"
