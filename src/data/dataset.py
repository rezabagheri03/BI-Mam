"""PyTorch Dataset for BI-Mam training and inference.

Supports all three VLM backbones (MedGemma, LLaVA-Med, Qwen2.5-VL) with per-model
tokenizers and image processors.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor

from src.data.dataset_loader import DICOMLoader, StudyLoader
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class BIMamSample:
    """A single training/evaluation sample."""
    patient_id: str
    images: List[np.ndarray]  # list of 2D numpy arrays in [0,1]
    prompt_text: str
    birads_label: str  # e.g., "2", "4A", "5"
    density: Optional[str] = None
    finding_descriptors: Optional[List[str]] = None
    report_text: Optional[str] = None
    is_proxy_label: bool = False
    split: str = "train"  # train | validation | test


class BIMamDataset(Dataset):
    """PyTorch Dataset for fine-tuning VLMs on mammography data.

    Loads DICOM images, constructs per-model prompts, and tokenizes for training.
    """

    def __init__(
        self,
        samples: List[BIMamSample],
        model_name: str,
        processor: Optional[AutoProcessor] = None,
        processor_name: Optional[str] = None,
        max_length: int = 2048,
        image_size: int = 224,
    ) -> None:
        self.samples = samples
        self.model_name = model_name
        self.max_length = max_length
        self.image_size = image_size

        if processor is None:
            if processor_name is None:
                raise ValueError("Either processor or processor_name must be provided.")
            self.processor = AutoProcessor.from_pretrained(processor_name, trust_remote_code=True)
        else:
            self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def _prepare_image(self, arr: np.ndarray) -> Image.Image:
        """Convert numpy array to PIL Image."""
        if arr.ndim == 2:
            img_uint8 = (arr * 255).astype(np.uint8)
            return Image.fromarray(img_uint8).convert("RGB")
        else:
            return Image.fromarray((arr * 255).astype(np.uint8)).convert("RGB")

    def _build_prompt(self, sample: BIMamSample) -> str:
        """Build a training prompt text from the sample."""
        prompt = (
            "You are a board-certified radiologist analyzing a mammogram.\n\n"
            "Describe the findings and assign a BI-RADS category.\n\n"
            f"Findings: {', '.join(sample.finding_descriptors) if sample.finding_descriptors else 'None reported'}\n"
            f"Breast density: {sample.density or 'Unknown'}\n\n"
            "Provide a structured report with: narrative, structured findings, density, and BI-RADS assessment."
        )
        return prompt

    def _build_label_text(self, sample: BIMamSample) -> str:
        """Build the target/label text for causal LM training."""
        label_text = (
            f"Findings: {sample.report_text or 'No specific findings reported.'}\n"
            f"BI-RADS: {sample.birads_label}\n"
            f"Breast density: {sample.density or 'Unknown'}\n"
        )
        return label_text

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # Prepare images
        pil_images = [self._prepare_image(img) for img in sample.images]

        # Build prompt + label text
        prompt = self._build_prompt(sample)
        label_text = self._build_label_text(sample)
        full_text = prompt + "\n\n" + label_text

        # Tokenize with processor
        # Different VLMs expect different input formats; we use the processor's chat template
        try:
            inputs = self.processor(
                text=full_text,
                images=pil_images,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
            )
        except Exception as e:
            # Fallback: some processors don't accept multiple images or text+images together
            logger.warning(f"Processor failed with images, trying text-only fallback: {e}")
            inputs = self.processor(
                text=full_text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
            )

        # Convert birads label to ordinal index
        from src.stage3.ordinal_probe import OrdinalBIRADSProbe
        label_idx = OrdinalBIRADSProbe.NAME_TO_INDEX.get(sample.birads_label, -1)
        if label_idx < 0:
            logger.warning(f"Unknown BI-RADS label '{sample.birads_label}' for patient {sample.patient_id}")
            label_idx = 0

        # Squeeze batch dimension added by processor
        result = {k: v.squeeze(0) for k, v in inputs.items()}
        result["labels"] = torch.tensor(label_idx, dtype=torch.long)
        result["patient_id"] = sample.patient_id
        result["is_proxy_label"] = sample.is_proxy_label

        return result


def build_datasets_from_splits(
    dataset_name: str,
    model_name: str,
    processor_name: Optional[str] = None,
) -> Tuple["BIMamDataset", "BIMamDataset", "BIMamDataset"]:
    """Build train/val/test BIMamDatasets from split JSON and raw data.

    This is a placeholder implementation that loads DICOMs and metadata
    from the expected directory structure. In practice, you need a CSV/JSON
    metadata file mapping patient_id to birads_label, density, etc.
    """
    split_path = Path(f"data/splits/{dataset_name}_splits.json")
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}. Run preprocessing first.")

    import json
    with open(split_path) as f:
        splits = json.load(f)

    # Load metadata (labels, reports, etc.)
    metadata_path = Path(f"data/processed/{dataset_name}/metadata.json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}. Run preprocessing first.")

    with open(metadata_path) as f:
        metadata = json.load(f)

    def _make_samples(patient_ids: List[str], split: str) -> List[BIMamSample]:
        samples = []
        dataset_path = Path(f"data/raw/{dataset_name}")
        loader = StudyLoader(dataset_path)
        for pid in patient_ids:
            meta = metadata.get(pid, {})
            try:
                study = loader.load_study(pid)
            except Exception as e:
                logger.warning(f"Could not load study for {pid}: {e}")
                continue
            images = [v["pixel_array"] for v in study.get("views", {}).values()]
            if not images:
                continue
            samples.append(BIMamSample(
                patient_id=pid,
                images=images,
                prompt_text="",  # filled by dataset.__getitem__
                birads_label=meta.get("birads", "1"),
                density=meta.get("density"),
                finding_descriptors=meta.get("finding_descriptors"),
                report_text=meta.get("report_text"),
                is_proxy_label=meta.get("is_proxy_label", False),
                split=split,
            ))
        return samples

    train_samples = _make_samples(splits.get("train", []), "train")
    val_samples = _make_samples(splits.get("validation", []), "validation")
    test_samples = _make_samples(splits.get("test", []), "test")

    logger.info(f"Built datasets: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    train_ds = BIMamDataset(train_samples, model_name, processor_name=processor_name)
    val_ds = BIMamDataset(val_samples, model_name, processor_name=processor_name)
    test_ds = BIMamDataset(test_samples, model_name, processor_name=processor_name)

    return train_ds, val_ds, test_ds
