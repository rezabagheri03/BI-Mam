"""Stage 3: QLoRA Training Pipeline for BI-Mam.

Handles:
- Setup QLoRA for all three models
- Training loop with hybrid loss, early stopping, MLflow logging
- Multi-seed reproducibility
- Checkpoint saving at best validation macro F1
"""

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from peft import get_peft_model
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor

from src.stage3.loss_functions import HybridLoss
from src.stage3.ordinal_probe import OrdinalBIRADSProbe
from src.stage3.qlora_config import QLoRAConfigManager
from src.utils.logging_utils import get_logger
from src.utils.mlflow_utils import log_checkpoint_artifact, start_run, end_run, log_config

logger = get_logger(__name__)


class BIMamTrainer:
    """Trainer for fine-tuning VLMs with QLoRA and ordinal classification probe."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config_manager = QLoRAConfigManager()
        self._checkpoints_dir = Path("src/stage3/checkpoints")
        self._checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def setup_qlora(self, model_name: str, base_model: Optional[nn.Module] = None) -> Tuple[nn.Module, Any, OrdinalBIRADSProbe]:
        """Setup QLoRA-wrapped model with ordinal probe.

        Args:
            model_name: Key from models.yaml.
            base_model: Optional pre-loaded base model (for reuse).

        Returns:
            (peft_model, processor, ordinal_probe)
        """
        models_cfg = self.config_manager._load_models_config()
        mcfg = models_cfg["models"][model_name]
        hf_id = mcfg["huggingface_model_id"]
        hidden_dim = mcfg["hidden_dim"]

        bnb_config = self.config_manager.get_bnb_config()
        lora_config = self.config_manager.get_lora_config(model_name)

        if base_model is None:
            logger.info(f"Loading base model {hf_id} for {model_name}")
            base_model = AutoModelForVision2Seq.from_pretrained(
                hf_id,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
        else:
            processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)

        peft_model = get_peft_model(base_model, lora_config)
        peft_model.print_trainable_parameters()

        ordinal_probe = OrdinalBIRADSProbe(hidden_dim=hidden_dim).to(self.device)

        return peft_model, processor, ordinal_probe

    def train(
        self,
        model_name: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        seed: int = 42,
        test_loader: Optional[DataLoader] = None,
    ) -> Path:
        """Train a single model with a given seed.

        CRITICAL INVARIANT: The test set must not be touched during training.
        If test_loader is passed, an assertion will raise.

        Args:
            model_name: Key from models.yaml.
            train_loader: Training data loader.
            val_loader: Validation data loader.
            seed: Random seed for reproducibility.
            test_loader: Must be None; raises AssertionError if provided.

        Returns:
            Path to the saved checkpoint.
        """
        assert test_loader is None, "Test set must not be passed to training. This is a critical invariant (INV-1)."

        # Reproducibility
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        tcfg = self.config_manager._load_training_config()["training"]
        lcfg = tcfg.get("loss", {})
        hybrid_loss_fn = HybridLoss(
            focal_weight=lcfg.get("hybrid_weight_focal", 0.5),
            qwk_weight=lcfg.get("hybrid_weight_qwk", 0.5),
            n_classes=10,
            gamma=lcfg.get("focal_gamma", 2.0),
        ).to(self.device)

        peft_model, processor, ordinal_probe = self.setup_qlora(model_name)
        peft_model.train()
        ordinal_probe.train()

        # Combine parameters
        optimizer = torch.optim.AdamW(
            list(peft_model.parameters()) + list(ordinal_probe.parameters()),
            lr=tcfg["optimizer"]["learning_rate"],
            weight_decay=tcfg["optimizer"]["weight_decay"],
        )

        patience = tcfg.get("early_stopping_patience", 3)
        metric_name = tcfg.get("early_stopping_metric", "macro_f1")
        max_epochs = tcfg.get("max_epochs", 20)
        grad_accum = tcfg.get("gradient_accumulation_steps", 8)
        max_grad_norm = tcfg.get("max_grad_norm", 1.0)

        best_metric = -float("inf")
        patience_counter = 0
        best_state = None
        best_probe_state = None

        start_run(run_name=f"train_{model_name}_seed{seed}", experiment_name="bimam")
        self.config_manager.log_full_config(model_name)

        for epoch in range(max_epochs):
            peft_model.train()
            ordinal_probe.train()
            total_loss = 0.0

            for step, batch in enumerate(train_loader):
                # Batch format: dict with 'input_ids', 'attention_mask', 'pixel_values', 'labels'
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                pixel_values = batch["pixel_values"].to(self.device)
                labels = batch["labels"].to(self.device)

                # Forward pass through VLM to get hidden states
                hidden_state = OrdinalBIRADSProbe.get_hidden_state(
                    peft_model, input_ids, attention_mask, pixel_values
                )
                probe_out = ordinal_probe(hidden_state)
                class_logits = probe_out["logits"]
                class_probs = probe_out["class_probabilities"]

                # Hybrid loss: focal loss uses surrogate logits, QWK uses class probabilities
                loss = hybrid_loss_fn(class_logits, class_probs, labels)
                loss = loss / grad_accum
                loss.backward()

                total_loss += loss.item() * grad_accum

                if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(
                        list(peft_model.parameters()) + list(ordinal_probe.parameters()),
                        max_grad_norm,
                    )
                    optimizer.step()
                    optimizer.zero_grad()

                if step % 10 == 0:
                    logger.info(f"Epoch {epoch+1}/{max_epochs} Step {step} — loss={loss.item():.4f}")

            # Validation
            peft_model.eval()
            ordinal_probe.eval()
            val_preds = []
            val_labels = []
            val_losses = []

            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    pixel_values = batch["pixel_values"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    hidden_state = OrdinalBIRADSProbe.get_hidden_state(
                        peft_model, input_ids, attention_mask, pixel_values
                    )
                    probe_out = ordinal_probe(hidden_state)
                    class_logits = probe_out["logits"]
                    class_probs = probe_out["class_probabilities"]
                    preds = class_probs.argmax(dim=1).cpu().tolist()
                    val_preds.extend(preds)
                    val_labels.extend(labels.cpu().tolist())

                    loss = hybrid_loss_fn(class_logits, class_probs, labels)
                    val_losses.append(loss.item())

            val_f1 = f1_score(val_labels, val_preds, average="macro")
            val_loss = np.mean(val_losses)
            logger.info(f"Epoch {epoch+1} — val_macro_f1={val_f1:.4f}, val_loss={val_loss:.4f}")

            # Early stopping
            if val_f1 > best_metric:
                best_metric = val_f1
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in peft_model.state_dict().items()}
                best_probe_state = {k: v.cpu().clone() for k, v in ordinal_probe.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping triggered at epoch {epoch+1}")
                    break

        # Restore best
        if best_state is not None:
            peft_model.load_state_dict(best_state)
        if best_probe_state is not None:
            ordinal_probe.load_state_dict(best_probe_state)

        checkpoint_path = self._checkpoints_dir / f"{model_name}_seed{seed}.pth"
        torch.save(
            {
                "model_state_dict": peft_model.state_dict(),
                "probe_state_dict": ordinal_probe.state_dict(),
                "best_metric": best_metric,
                "seed": seed,
            },
            checkpoint_path,
        )
        log_checkpoint_artifact(checkpoint_path)
        end_run()
        logger.info(f"Saved checkpoint to {checkpoint_path}")
        return checkpoint_path

    def train_all_models(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        model_names: Optional[List[str]] = None,
    ) -> Dict[str, List[Path]]:
        """Train all models × all seeds.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            model_names: List of model names to train. Defaults to all three.

        Returns:
            Dictionary mapping model_name to list of checkpoint paths (one per seed).
        """
        if model_names is None:
            model_names = ["medgemma_4b", "llava_med_7b", "qwen25_vl_7b"]

        seeds = self.config_manager._load_training_config()["training"]["seeds"]
        results: Dict[str, List[Path]] = {}

        for model_name in model_names:
            model_ckpts = []
            for seed in seeds:
                ckpt = self.train(model_name, train_loader, val_loader, seed=seed)
                model_ckpts.append(ckpt)
            results[model_name] = model_ckpts

        return results
