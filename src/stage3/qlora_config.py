"""Stage 3: QLoRA Configuration Utilities.

Loads, validates, and produces PEFT / BitsAndBytes configuration objects.
"""

import json
from pathlib import Path
from typing import Dict

import torch
import yaml
from peft import LoraConfig
from transformers import BitsAndBytesConfig

from src.utils.logging_utils import get_logger
from src.utils.mlflow_utils import get_config_hash, log_config

logger = get_logger(__name__)


class QLoRAConfigManager:
    """Manages QLoRA and quantization configuration for all models."""

    def __init__(self, training_config_path: Path = Path("configs/training.yaml"), models_config_path: Path = Path("configs/models.yaml")) -> None:
        self.training_config_path = Path(training_config_path)
        self.models_config_path = Path(models_config_path)
        self._training_cfg: Dict = None
        self._models_cfg: Dict = None

    def _load_training_config(self) -> Dict:
        if self._training_cfg is None:
            with open(self.training_config_path) as f:
                self._training_cfg = yaml.safe_load(f)
        return self._training_cfg

    def _load_models_config(self) -> Dict:
        if self._models_cfg is None:
            with open(self.models_config_path) as f:
                self._models_cfg = yaml.safe_load(f)
        return self._models_cfg

    def get_bnb_config(self) -> BitsAndBytesConfig:
        """Produce BitsAndBytesConfig for 4-bit quantization."""
        qcfg = self._load_training_config()["quantization"]
        return BitsAndBytesConfig(
            load_in_4bit=qcfg.get("load_in_4bit", True),
            bnb_4bit_compute_dtype=getattr(torch, qcfg.get("bnb_4bit_compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=qcfg.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_quant_type=qcfg.get("bnb_4bit_quant_type", "nf4"),
        )

    def get_lora_config(self, model_name: str) -> LoraConfig:
        """Produce LoraConfig for a given model.

        Args:
            model_name: Key from models.yaml (e.g., 'medgemma_4b').
        """
        tcfg = self._load_training_config()
        mcfg = self._load_models_config()["models"][model_name]
        lora_cfg = tcfg["lora"]

        return LoraConfig(
            r=lora_cfg.get("rank", 16),
            lora_alpha=lora_cfg.get("alpha", 32),
            target_modules=mcfg.get("qlora_target_modules", []),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            bias=lora_cfg.get("bias", "none"),
            task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        )

    def log_full_config(self, model_name: str) -> str:
        """Log the complete configuration to MLflow and return its hash."""
        tcfg = self._load_training_config()
        mcfg = self._load_models_config()["models"][model_name]
        full_config = {
            "model_name": model_name,
            "model_config": mcfg,
            "training_config": tcfg,
        }
        config_hash = get_config_hash(full_config)
        log_config(full_config, artifact_name=f"config_{model_name}.json")
        logger.info(f"Logged QLoRA config for {model_name} (hash={config_hash})")
        return config_hash
