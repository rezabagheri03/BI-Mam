"""Stage 2: Embedding Pipeline.

Primary: MammoCLIP (or BiomedCLIP fallback).
Builds FAISS index from training cases only.
"""

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class MammographyEmbeddingPipeline:
    """Embedding pipeline for image, text, and multimodal retrieval."""

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._embed_dim = 512

    def _load_model(self) -> None:
        """Lazy-load the embedding model."""
        if self._model is not None:
            return

        try:
            from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor
            # Try MammoCLIP primary
            model_id = self.model_name or "mammoclip/mammoclip-vit-b-16"
            logger.info(f"Loading embedding model: {model_id}")
            self._model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(self.device).eval()
            self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self._processor = CLIPImageProcessor.from_pretrained(model_id)
            logger.info("MammoCLIP loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load MammoCLIP ({e}). Falling back to BiomedCLIP.")
            model_id = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
            from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor
            self._model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(self.device).eval()
            self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self._processor = CLIPImageProcessor.from_pretrained(model_id)
            logger.info("BiomedCLIP fallback loaded successfully.")

    def embed_image(self, image_array: np.ndarray) -> np.ndarray:
        """Embed a single image.

        Args:
            image_array: numpy array in [0, 1] (grayscale or RGB).

        Returns:
            Normalized embedding vector as numpy array.
        """
        self._load_model()

        # Convert to PIL Image (RGB)
        if image_array.ndim == 2:
            img_uint8 = (image_array * 255).astype(np.uint8)
            pil_image = Image.fromarray(img_uint8).convert("RGB")
        else:
            pil_image = Image.fromarray((image_array * 255).astype(np.uint8))

        inputs = self._processor(images=pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            image_features = self._model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        return image_features.cpu().numpy()[0]

    def embed_text(self, report_text: str) -> np.ndarray:
        """Embed a text report.

        Args:
            report_text: Clinical report text.

        Returns:
            Normalized embedding vector as numpy array.
        """
        self._load_model()

        inputs = self._tokenizer(report_text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            text_features = self._model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features.cpu().numpy()[0]

    def embed_multimodal(self, image_array: np.ndarray, report_text: str, alpha: float = 0.6) -> np.ndarray:
        """Compute weighted combination of image and text embeddings.

        Args:
            image_array: numpy array in [0, 1].
            report_text: Clinical report text.
            alpha: Weight for image embedding (default 0.6).

        Returns:
            L2-normalized multimodal embedding vector.
        """
        image_emb = self.embed_image(image_array)
        text_emb = self.embed_text(report_text)
        combined = alpha * image_emb + (1 - alpha) * text_emb
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm
        return combined

    def build_index(
        self,
        training_cases: List[Dict[str, any]],
        index_path: Path,
        embedding_type: str = "multimodal",
        forbidden_patient_ids: Optional[set] = None,
    ) -> Path:
        """Build a FAISS index from training cases.

        Args:
            training_cases: List of dicts with keys 'image', 'report', 'birads', 'patient_id'.
            index_path: Directory to save index and metadata.
            embedding_type: 'image', 'text', or 'multimodal'.
            forbidden_patient_ids: Set of patient IDs that must NOT appear in the index
                (e.g., validation and test split IDs). If provided, raises ValueError
                if any forbidden ID is found.

        Returns:
            Path to saved index directory.

        Raises:
            ValueError: If any forbidden patient ID appears in training_cases, or if
                any case has split != 'train'.
        """
        import faiss

        index_path = Path(index_path)
        index_path.mkdir(parents=True, exist_ok=True)

        embeddings = []
        metadata = []

        for case in training_cases:
            # Invariant: index must only contain training split cases (INV-1)
            patient_id = case.get("patient_id")
            if patient_id is None:
                raise ValueError("Every training case must have a patient_id")
            if forbidden_patient_ids is not None and patient_id in forbidden_patient_ids:
                raise ValueError(
                    f"Forbidden patient_id {patient_id} found in training_cases. "
                    f"The FAISS index must only contain training split cases."
                )
            if case.get("split") is not None and case.get("split") != "train":
                raise ValueError(
                    f"Case {patient_id} has split={case.get('split')}, but only 'train' cases "
                    f"are allowed in the FAISS index."
                )

            if embedding_type == "multimodal":
                emb = self.embed_multimodal(case["image"], case["report"])
            elif embedding_type == "image":
                emb = self.embed_image(case["image"])
            else:
                emb = self.embed_text(case["report"])
            embeddings.append(emb)
            metadata.append({
                "patient_id": patient_id,
                "birads_class": case.get("birads"),
                "report_text": case.get("report", "")[:500],
                "image_path": case.get("image_path", ""),
            })

        embeddings = np.array(embeddings, dtype=np.float32)

        # Build FAISS index
        d = embeddings.shape[1]
        if len(embeddings) > 10000:
            quantizer = faiss.IndexFlatL2(d)
            nlist = min(256, len(embeddings) // 10)
            index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
            index.train(embeddings)
        else:
            index = faiss.IndexFlatL2(d)

        index.add(embeddings)

        # Save index and metadata
        faiss.write_index(index, str(index_path / "index.faiss"))
        meta_path = index_path / "metadata.csv"
        with open(meta_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["patient_id", "birads_class", "report_text", "image_path"])
            writer.writeheader()
            writer.writerows(metadata)

        logger.info(f"Built FAISS index with {len(embeddings)} vectors at {index_path}")
        return index_path

    def load_index(self, index_path: Path) -> Tuple[Any, List[Dict]]:
        """Load a FAISS index and its metadata.

        Args:
            index_path: Directory containing index.faiss and metadata.csv.

        Returns:
            (faiss_index, metadata_list)
        """
        import faiss
        index = faiss.read_index(str(index_path / "index.faiss"))
        metadata = []
        meta_path = index_path / "metadata.csv"
        if meta_path.exists():
            with open(meta_path, newline="") as f:
                reader = csv.DictReader(f)
                metadata = list(reader)
        return index, metadata
