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
        """Lazy-load the embedding model with quality logging (Solution #13B)."""
        if self._model is not None:
            return

        try:
            from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor
            model_id = self.model_name or "mammoclip/mammoclip-vit-b-16"
            logger.info(f"Loading embedding model: {model_id}")
            self._model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(self.device).eval()
            self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self._processor = CLIPImageProcessor.from_pretrained(model_id)
            self._active_model_id = model_id
            logger.info(f"MammoCLIP loaded successfully. Model: {model_id}")
        except Exception as e:
            logger.warning(f"Failed to load MammoCLIP ({e}). Falling back to BiomedCLIP.")
            model_id = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
            from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor
            self._model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(self.device).eval()
            self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self._processor = CLIPImageProcessor.from_pretrained(model_id)
            self._active_model_id = model_id
            logger.warning(
                f"BiomedCLIP fallback loaded. Model: {model_id}. "
                f"NOTE: BiomedCLIP is not fine-tuned on mammography. "
                f"RAG retrieval quality may be reduced. "
                f"Consider fine-tuning CLIP on VinDr-Mammo for better results."
            )

    @property
    def active_model_id(self) -> str:
        """Return the ID of the currently loaded embedding model."""
        return getattr(self, "_active_model_id", "unknown")

    def get_embedding_quality_report(self, sample_images: Optional[List[np.ndarray]] = None) -> Dict:
        """Generate embedding quality benchmark report (Solution #13B).

        Computes self-similarity statistics to verify the embedding space
        is well-structured even without ground truth labels.
        """
        self._load_model()
        report = {"model": self.active_model_id}

        if sample_images is None or len(sample_images) < 2:
            report["status"] = "no_samples"
            return report

        embeddings = np.array([self.embed_image(img) for img in sample_images])
        # Compute pairwise cosine similarities
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normalized = embeddings / norms
        sim_matrix = np.dot(normalized, normalized.T)

        # Statistics
        np.fill_diagonal(sim_matrix, np.nan)
        report["mean_pairwise_similarity"] = float(np.nanmean(sim_matrix))
        report["std_pairwise_similarity"] = float(np.nanstd(sim_matrix))
        report["min_pairwise_similarity"] = float(np.nanmin(sim_matrix))
        report["max_pairwise_similarity"] = float(np.nanmax(sim_matrix))
        report["n_samples"] = len(sample_images)

        # Embedding norm statistics
        report["mean_embedding_norm"] = float(np.mean(norms))
        report["embedding_dim"] = int(embeddings.shape[1])

        if "BiomedCLIP" in self.active_model_id:
            report["warning"] = (
                "Using BiomedCLIP fallback (not mammography-specific). "
                "Embedding quality may be reduced vs. MammoCLIP."
            )

        logger.info(f"Embedding quality report: {report}")
        return report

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
        use_hnsw: bool = True,
    ) -> Path:
        """Build a FAISS index from training cases.

        Args:
            training_cases: List of dicts with keys 'image', 'report', 'birads', 'patient_id'.
            index_path: Directory to save index and metadata.
            embedding_type: 'image', 'text', or 'multimodal'.
            forbidden_patient_ids: Set of patient IDs that must NOT appear in the index
                (e.g., validation and test split IDs). If provided, raises ValueError
                if any forbidden ID is found.
            use_hnsw: If True (default), use HNSW index for better recall-speed tradeoff.
                Falls back to FlatL2 for small datasets (< 100 cases).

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

        # Build FAISS index — HNSW for better recall-speed tradeoff (Solution #9B)
        d = embeddings.shape[1]
        n = len(embeddings)
        if use_hnsw and n >= 100:
            # HNSW-32: 32 links per node, efConstruction=200 for build quality
            index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_L2)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 64
            index.add(embeddings)
            logger.info(f"Built HNSW index with {n} vectors (dim={d}) at {index_path}")
        elif n > 10000:
            quantizer = faiss.IndexFlatL2(d)
            nlist = min(256, n // 10)
            index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
            index.train(embeddings)
            index.add(embeddings)
            logger.info(f"Built IVF index with {n} vectors at {index_path}")
        else:
            index = faiss.IndexFlatL2(d)
            index.add(embeddings)
            logger.info(f"Built FlatL2 index with {n} vectors at {index_path}")

        # Save index
        faiss.write_index(index, str(index_path / "index.faiss"))

        # Save metadata WITH full embedding vectors for exact MMR (Solution #9A)
        meta_path = index_path / "metadata.csv"
        emb_dim = embeddings.shape[1]
        fieldnames = ["patient_id", "birads_class", "report_text", "image_path"] + [f"emb_{i}" for i in range(emb_dim)]
        with open(meta_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for meta, emb in zip(metadata, embeddings):
                row = dict(meta)
                for i in range(emb_dim):
                    row[f"emb_{i}"] = float(emb[i])
                writer.writerow(row)

        # Save embedding dimension for load_index
        dim_path = index_path / "embedding_dim.txt"
        dim_path.write_text(str(emb_dim))

        logger.info(f"Saved metadata with full embeddings ({emb_dim} dims) at {meta_path}")
        return index_path

    def load_index(self, index_path: Path) -> Tuple[Any, List[Dict], np.ndarray]:
        """Load a FAISS index and its metadata.

        Args:
            index_path: Directory containing index.faiss and metadata.csv.

        Returns:
            (faiss_index, metadata_list, embedding_matrix[n, d])
        """
        import faiss
        index = faiss.read_index(str(index_path / "index.faiss"))
        metadata = []
        embeddings = []
        meta_path = index_path / "metadata.csv"
        if meta_path.exists():
            with open(meta_path, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    meta = {k: v for k, v in row.items() if not k.startswith("emb_")}
                    emb_vals = [float(row[f"emb_{i}"]) for i in range(len(row) - 4) if f"emb_{i}" in row]
                    metadata.append(meta)
                    embeddings.append(emb_vals)
        emb_matrix = np.array(embeddings, dtype=np.float32) if embeddings else None
        return index, metadata, emb_matrix
