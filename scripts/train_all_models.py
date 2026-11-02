#!/usr/bin/env python3
"""Train all BI-Mam models across all seeds using QLoRA fine-tuning.

Cross-platform. 12GB VRAM optimizations: sequential model training, gradient checkpointing, CPU offloading.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow direct execution

from src.data.dataset import BIMamDataset, build_datasets_from_splits
from src.stage3.training import BIMamTrainer
from src.utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


def train_loader_factory(model_name: str, dataset_name: str):
    """Create per-model training DataLoader."""
    try:
        train_ds, val_ds, _ = build_datasets_from_splits(dataset_name, model_name)
        return DataLoader(
            train_ds,
            batch_size=1,
            shuffle=True,
            num_workers=0,  # Windows: avoid multiprocessing issues
            pin_memory=False,  # Windows compatibility
        )
    except Exception as e:
        logger.error(f"Failed to build training loader for {model_name}: {e}")
        raise


def val_loader_factory(model_name: str, dataset_name: str):
    """Create per-model validation DataLoader."""
    try:
        train_ds, val_ds, _ = build_datasets_from_splits(dataset_name, model_name)
        return DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )
    except Exception as e:
        logger.error(f"Failed to build validation loader for {model_name}: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Train all BI-Mam models")
    parser.add_argument("--dataset", required=True, choices=["vindr_mammo", "dmid", "all"], help="Dataset to train on")
    parser.add_argument("--models", nargs="+", default=None, help="Models to train (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456], help="Random seeds")
    parser.add_argument("--device", default=None, help="CUDA device (default: auto)")
    args = parser.parse_args()

    if args.device:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    datasets = ["vindr_mammo", "dmid"] if args.dataset == "all" else [args.dataset]
    model_names = args.models or ["medgemma_4b", "llava_med_7b", "qwen25_vl_7b"]

    for dataset_name in datasets:
        logger.info(f"=== Training on {dataset_name} ===")
        
        # Check if data exists
        split_file = Path(f"data/splits/{dataset_name}_splits.json")
        if not split_file.exists():
            logger.error(f"Split file not found: {split_file}. Run preprocessing first.")
            sys.exit(1)

        trainer = BIMamTrainer(device=args.device)
        
        # 12GB VRAM: sequential model training
        for model_name in model_names:
            logger.info(f"Training {model_name} on {dataset_name}")
            
            try:
                train_loader = train_loader_factory(model_name, dataset_name)
                val_loader = val_loader_factory(model_name, dataset_name)
                
                for seed in args.seeds:
                    logger.info(f"  Seed {seed}...")
                    checkpoint = trainer.train(
                        model_name=model_name,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        seed=seed,
                        test_loader=None,  # INV-1: test set never touched
                    )
                    logger.info(f"  Saved checkpoint: {checkpoint}")
                
                # Clear GPU cache between models
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    logger.info(f"GPU cache cleared after {model_name}")
                    
            except Exception as e:
                logger.error(f"Training failed for {model_name}: {e}", exc_info=True)
                continue

    logger.info("Training complete.")


if __name__ == "__main__":
    setup_logging()
    main()
