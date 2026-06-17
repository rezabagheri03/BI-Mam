"""Model registry for BI-Mam.

Tracks available models, their status, and configuration.
"""

import yaml
from pathlib import Path
from typing import Dict, List, Optional

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ModelRegistry:
    """Registry of VLM models and their runtime status."""

    def __init__(self, config_path: Path = Path("configs/models.yaml")) -> None:
        self.config_path = Path(config_path)
        self._config: Optional[Dict] = None
        self._status: Dict[str, Dict[str, any]] = {}

    def _load_config(self) -> Dict:
        if self._config is None:
            with open(self.config_path) as f:
                self._config = yaml.safe_load(f)
        return self._config

    def list_models(self) -> List[str]:
        """Return list of registered model names."""
        return list(self._load_config()["models"].keys())

    def get_model_info(self, model_name: str) -> Dict:
        """Return configuration dict for a model."""
        return self._load_config()["models"][model_name]

    def check_status(self, ollama_host: str = "http://localhost:11434") -> Dict[str, Dict]:
        """Check runtime status of all models via Ollama API."""
        import requests
        try:
            resp = requests.get(f"{ollama_host.rstrip('/')}/api/tags", timeout=10)
            resp.raise_for_status()
            ollama_models = {m["name"]: m for m in resp.json().get("models", [])}
        except Exception as e:
            logger.warning(f"Could not reach Ollama at {ollama_host}: {e}")
            ollama_models = {}

        for model_name in self.list_models():
            tag = self.get_model_info(model_name).get("ollama_model_tag")
            self._status[model_name] = {
                "configured": True,
                "ollama_tag": tag,
                "ollama_available": tag in ollama_models,
                "hf_id": self.get_model_info(model_name).get("huggingface_model_id"),
            }

        return self._status

    def get_available_models(self, ollama_host: str = "http://localhost:11434") -> List[str]:
        """Return list of models that are currently available in Ollama."""
        self.check_status(ollama_host)
        return [m for m, s in self._status.items() if s.get("ollama_available", False)]
