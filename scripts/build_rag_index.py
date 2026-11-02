#!/usr/bin/env python3
"""Build FAISS RAG index from training split embeddings.

Cross-platform. For 12GB VRAM, uses CPU by default for embedding computation.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow direct execution

from src.data.dataset_loader import StudyLoader
from src.stage2.embeddings import MammographyEmbeddingPipeline
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_index(dataset_name: str, embedding_type: str = "multimodal", device: str = None):
    """Build FAISS index for a dataset's training split."""
    split_path = Path(f"data/splits/{dataset_name}_splits.json")
    if not split_path.exists():
        logger.error(f"Split file not found: {split_path}. Run preprocessing first.")
        return False

    with open(split_path) as f:
        splits = json.load(f)
    
    train_ids = splits.get("train", [])
    if not train_ids:
        logger.error(f"No training patients found in {dataset_name} splits.")
        return False

    logger.info(f"Building RAG index for {dataset_name}: {len(train_ids)} training cases")
    
    # 12GB VRAM: default to CPU for embeddings unless explicitly overridden
    if device is None:
        device = os.environ.get("EMBEDDING_DEVICE", "cpu")
    
    embed_pipeline = MammographyEmbeddingPipeline(device=device)
    
    raw_dir = Path(f"data/raw/{dataset_name}")
    loader = StudyLoader(raw_dir)
    
    training_cases = []
    for pid in tqdm(train_ids, desc="Loading training cases"):
        try:
            study = loader.load_study(pid)
            views = study.get("views", {})
            if not views:
                continue
            # Use first available view image for embedding
            first_view = next(iter(views.values()))
            image = first_view.get("pixel_array")
            if image is None:
                continue
            
            # Load report text if available
            report_text = ""
            report_path = Path(f"data/processed/{dataset_name}/reports/{pid}.txt")
            if report_path.exists():
                report_text = report_path.read_text(encoding="utf-8")
            
            # Get BI-RADS label from splits metadata
            birads = splits.get("class_distribution", {}).get("train", {}).get("birads_map", {}).get(pid, "1")
            
            training_cases.append({
                "patient_id": pid,
                "image": image,
                "report": report_text,
                "birads": birads,
                "split": "train",
            })
        except Exception as e:
            logger.warning(f"Failed to load case {pid}: {e}")
            continue

    if not training_cases:
        logger.error("No training cases could be loaded. Check data paths.")
        return False

    output_dir = Path(f"data/embeddings/{dataset_name}_index")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Build index with forbidden validation/test IDs
    forbidden_ids = set(splits.get("validation", []) + splits.get("test", []))
    
    try:
        embed_pipeline.build_index(training_cases, output_dir, embedding_type=embedding_type, forbidden_patient_ids=forbidden_ids)
        logger.info(f"RAG index built successfully at {output_dir}")
        return True
    except Exception as e:
        logger.error(f"Index building failed: {e}", exc_info=True)
        return False


def main():
    parser = argparse.ArgumentParser(description="Build RAG index for BI-Mam")
    parser.add_argument("--dataset", required=True, choices=["vindr_mammo", "dmid", "all"], help="Dataset to index")
    parser.add_argument("--embedding-type", default="multimodal", choices=["multimodal", "image", "text"], help="Embedding type")
    parser.add_argument("--device", default=None, help="Device for embedding (cpu/cuda). Default: cpu for 12GB VRAM")
    args = parser.parse_args()

    datasets = ["vindr_mammo", "dmid"] if args.dataset == "all" else [args.dataset]
    
    for dataset in datasets:
        logger.info(f"Building RAG index for {dataset}...")
        if not build_index(dataset, args.embedding_type, args.device):
            logger.error(f"Failed to build index for {dataset}")


if __name__ == "__main__":
    main()
