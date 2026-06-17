"""Stage 0A: Image Quality Assessor.

This model is trained on synthetic artifacts and must be validated on real rejected
acquisitions (minimum n=50 from an IRB-approved clinical source) before any deployment claim.
Results on synthetic validation sets do not guarantee performance on real quality failures.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.utils.dicom_utils import random_artifact
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class _GrayscaleAdapter(nn.Module):
    """Adapt first conv layer from RGB (3 channels) to grayscale (1 channel) by averaging weights."""

    def __init__(self, original_conv: nn.Conv2d) -> None:
        super().__init__()
        in_channels = 1
        out_channels = original_conv.out_channels
        kernel_size = original_conv.kernel_size
        stride = original_conv.stride
        padding = original_conv.padding
        bias = original_conv.bias is not None

        new_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        with torch.no_grad():
            new_conv.weight[:] = original_conv.weight.mean(dim=1, keepdim=True)
            if bias:
                new_conv.bias[:] = original_conv.bias
        self.conv = new_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ImageQualityAssessor(nn.Module):
    """EfficientNet-B0 based quality assessor for mammography views.

    Outputs 4 logits: [adequate, blur, position_error, exposure_error].
    """

    LABELS = ["adequate", "blur", "position_error", "exposure_error"]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)

        # Adapt first conv to grayscale
        if hasattr(self.backbone, "conv_stem"):
            original_conv = self.backbone.conv_stem
            self.backbone.conv_stem = _GrayscaleAdapter(original_conv)
        elif hasattr(self.backbone, "features") and hasattr(self.backbone.features, "conv_stem"):
            original_conv = self.backbone.features.conv_stem
            self.backbone.features.conv_stem = _GrayscaleAdapter(original_conv)

        self.classifier = nn.Linear(self.backbone.num_features, len(self.LABELS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape [B, 1, H, W] or [B, H, W].

        Returns:
            Logits tensor of shape [B, 4].
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim == 4 and x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def assess_view(self, image_array: np.ndarray) -> Dict[str, any]:
        """Assess a single view.

        Args:
            image_array: 2D numpy array.

        Returns:
            Dictionary with quality_class, is_adequate, confidence, quality_logits.
        """
        self.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0).float()
            logits = self.forward(tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(probs.argmax())
        quality_class = self.LABELS[pred_idx]
        is_adequate = quality_class == "adequate"
        confidence = float(probs[pred_idx])

        return {
            "quality_class": quality_class,
            "is_adequate": is_adequate,
            "confidence": confidence,
            "quality_logits": logits.cpu().numpy()[0].tolist(),
        }

    def assess_study(self, views_dict: Dict[str, Dict[str, any]]) -> Dict[str, any]:
        """Assess all views in a study.

        Args:
            views_dict: Dictionary keyed by view name with 'pixel_array' values.

        Returns:
            Dictionary with per_view results and overall_adequate flag.
        """
        per_view = {}
        overall_adequate = True

        for view_name, view_data in views_dict.items():
            arr = view_data.get("pixel_array")
            if arr is None:
                continue
            result = self.assess_view(arr)
            per_view[view_name] = result
            if not result["is_adequate"]:
                overall_adequate = False

        return {
            "per_view": per_view,
            "overall_adequate": overall_adequate,
        }


def _load_adequate_vindr_samples(max_samples: int = 500) -> Optional[List[np.ndarray]]:
    """Attempt to load real adequate mammograms from VinDr-Mammo training split.

    Returns a list of numpy arrays, or None if data is not available.
    """
    vindr_path = Path("data/raw/vindr_mammo")
    if not vindr_path.exists():
        return None

    try:
        from src.data.dataset_loader import DICOMLoader
        samples = []
        for dcm in vindr_path.rglob("*.dcm"):
            if len(samples) >= max_samples:
                break
            try:
                arr, _ = DICOMLoader.load(dcm)
                if arr is not None and arr.size > 0:
                    samples.append(arr)
            except Exception:
                continue
        if len(samples) == 0:
            return None
        return samples
    except Exception as e:
        logger.warning(f"Could not load VinDr-Mammo samples for adequate class: {e}")
        return None


def _generate_synthetic_training_data(n_samples: int = 1000) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic training pairs using artifact augmentation.

    If VinDr-Mammo data is available, real adequate mammograms are used for the
    'adequate' class as required by the specification. Otherwise, falls back to
    fully synthetic images with a prominent warning.
    """
    images = []
    labels = []
    label_map = {"adequate": 0, "blur": 1, "position_error": 2, "exposure_error": 3}

    # Attempt to load real adequate samples from VinDr-Mammo
    real_adequate = _load_adequate_vindr_samples(max_samples=n_samples // 4)
    if real_adequate is not None and len(real_adequate) > 0:
        logger.info(f"Using {len(real_adequate)} real VinDr-Mammo samples for 'adequate' class.")
    else:
        logger.warning(
            "VinDr-Mammo data not available. Using fully synthetic images for the 'adequate' class. "
            "This is a placeholder and must be replaced with real data before deployment."
        )

    n_per_class = n_samples // 4
    for _ in range(n_per_class):
        if real_adequate is not None and len(real_adequate) > 0:
            base = real_adequate[np.random.randint(0, len(real_adequate))].copy()
        else:
            # Synthetic mammogram-like image
            base = np.random.rand(512, 512).astype(np.float32)
            for _ in range(5):
                cx, cy = np.random.randint(100, 412), np.random.randint(100, 412)
                r = np.random.randint(30, 80)
                Y, X = np.ogrid[:512, :512]
                dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
                base[dist < r] += 0.3
            base = np.clip(base, 0.0, 1.0)

        # For adequate class, use the base image directly (50% of the time) or a mild artifact
        if np.random.rand() < 0.5:
            images.append(base)
            labels.append(label_map["adequate"])
        else:
            aug, label_str = random_artifact(base)
            images.append(aug)
            labels.append(label_map[label_str])

    # Ensure balanced counts: if we overshoot, trim; if undershoot, augment
    counts = {label_map[k]: 0 for k in label_map}
    for lbl in labels:
        counts[lbl] += 1
    for label_str, label_idx in label_map.items():
        while counts[label_idx] < n_per_class:
            if real_adequate is not None and label_str == "adequate" and len(real_adequate) > 0:
                base = real_adequate[np.random.randint(0, len(real_adequate))].copy()
                images.append(base)
            else:
                base = np.random.rand(512, 512).astype(np.float32)
                for _ in range(5):
                    cx, cy = np.random.randint(100, 412), np.random.randint(100, 412)
                    r = np.random.randint(30, 80)
                    Y, X = np.ogrid[:512, :512]
                    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
                    base[dist < r] += 0.3
                base = np.clip(base, 0.0, 1.0)
                aug, _ = random_artifact(base)
                images.append(aug)
            labels.append(label_idx)
            counts[label_idx] += 1

    # Convert to tensors
    tensor_images = torch.stack([torch.from_numpy(img).unsqueeze(0) for img in images])
    tensor_labels = torch.tensor(labels, dtype=torch.long)
    return tensor_images, tensor_labels


def train_quality_assessor(
    output_path: Path,
    n_samples: int = 2000,
    epochs: int = 20,
    patience: int = 3,
    batch_size: int = 16,
    val_ratio: float = 0.2,
) -> ImageQualityAssessor:
    """Train the quality assessor on synthetic artifacts.

    Returns:
        Trained ImageQualityAssessor.
    """
    logger.info("Generating training data for quality assessor...")
    images, labels = _generate_synthetic_training_data(n_samples)

    # Split train/val
    n_val = int(len(images) * val_ratio)
    indices = torch.randperm(len(images))
    train_idx = indices[n_val:]
    val_idx = indices[:n_val]

    train_ds = TensorDataset(images[train_idx], labels[train_idx])
    val_ds = TensorDataset(images[val_idx], labels[val_idx])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = ImageQualityAssessor(pretrained=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                preds = logits.argmax(dim=1)
                val_preds.extend(preds.cpu().tolist())
                val_labels.extend(yb.cpu().tolist())

        from sklearn.metrics import f1_score
        val_f1 = f1_score(val_labels, val_preds, average="macro")
        logger.info(f"Epoch {epoch + 1}/{epochs} — train_loss={train_loss:.3f}, val_macro_f1={val_f1:.3f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    logger.info(f"Saved quality assessor checkpoint to {output_path}")

    return model
