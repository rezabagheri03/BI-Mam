"""VLM Client with dual-mode operation: Ollama for generation, HuggingFace for hidden states.

Includes rate limiting, retry with exponential backoff, and base64 image encoding for Ollama.
"""

import base64
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class VLMClient:
    """Dual-mode VLM client supporting Ollama (fast inference) and HuggingFace (hidden states)."""

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        model_name: str = "medgemma_4b",
        models_config_path: str = "configs/models.yaml",
    ) -> None:
        self.ollama_host = ollama_host.rstrip("/")
        self.model_name = model_name
        self.models_config_path = Path(models_config_path)
        self._config: Optional[Dict] = None
        self._hf_model: Optional[Any] = None
        self._hf_processor: Optional[Any] = None
        self._hf_model_id: Optional[str] = None

    def _load_config(self) -> Dict:
        if self._config is None:
            import yaml
            with open(self.models_config_path) as f:
                self._config = yaml.safe_load(f)
        return self._config

    def _get_ollama_tag(self) -> str:
        cfg = self._load_config()["models"][self.model_name]
        return cfg["ollama_model_tag"]

    def _get_hf_model_id(self) -> str:
        cfg = self._load_config()["models"][self.model_name]
        return cfg["huggingface_model_id"]

    def _load_hf_model(self) -> Tuple[Any, Any]:
        """Lazy-load HuggingFace model and processor for hidden state extraction."""
        hf_id = self._get_hf_model_id()
        if self._hf_model is None or self._hf_model_id != hf_id:
            logger.info(f"Loading HuggingFace model {hf_id} for hidden state extraction")
            self._hf_model = AutoModelForVision2Seq.from_pretrained(
                hf_id,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            self._hf_processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
            self._hf_model_id = hf_id
        return self._hf_model, self._hf_processor

    def _encode_image(self, image_array: np.ndarray) -> str:
        """Encode numpy image array to base64 JPEG."""
        if image_array.ndim == 2:
            img = (image_array * 255).astype(np.uint8)
            pil_img = Image.fromarray(img).convert("RGB")
        else:
            pil_img = Image.fromarray((image_array * 255).astype(np.uint8))
        import io
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def generate_report(
        self,
        prompt: str,
        images: List[np.ndarray],
        model_name: Optional[str] = None,
    ) -> str:
        """Generate a report using Ollama.

        Args:
            prompt: Text prompt.
            images: List of numpy image arrays.
            model_name: Override model name.

        Returns:
            Generated text string.
        """
        model = model_name or self.model_name
        tag = self._get_ollama_tag()

        payload = {
            "model": tag,
            "prompt": prompt,
            "images": [self._encode_image(img) for img in images],
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 1024,
            },
        }

        max_retries = 3
        delays = [1, 2, 4]
        for attempt in range(max_retries):
            try:
                resp = requests.post(f"{self.ollama_host}/api/generate", json=payload, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                return data.get("response", "")
            except Exception as e:
                logger.warning(f"Ollama generation attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(delays[attempt] + np.random.uniform(0, 1))  # jitter
                else:
                    raise RuntimeError(f"Ollama generation failed after {max_retries} retries: {e}")

    def get_hidden_state(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        model_name: Optional[str] = None,
    ) -> torch.Tensor:
        """Extract final hidden state from HuggingFace model.

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            pixel_values: [batch, channels, H, W]
            model_name: Override model name.

        Returns:
            Tensor of shape [batch, hidden_dim].
        """
        model, processor = self._load_hf_model()
        model.eval()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                output_hidden_states=True,
            )
            hidden_states = outputs.hidden_states[-1]
            last_token_hidden = hidden_states[:, -1, :]
        return last_token_hidden

    def generate_constrained_json(
        self,
        prompt: str,
        images: List[np.ndarray],
        schema_class: Any,
    ) -> Any:
        """Generate and validate JSON output constrained by a Pydantic schema.

        Uses outlines if available; falls back to regex extraction + Pydantic.
        """
        from src.stage2 import constrained_json_decode
        # Create a temporary VLM client wrapper for the decoder interface
        self_for_decode = _VLMDecodeWrapper(self, prompt, images)
        return constrained_json_decode(prompt, schema_class, self_for_decode)


class _VLMDecodeWrapper:
    """Thin wrapper so constrained_json_decode can call generate()."""

    def __init__(self, client: VLMClient, prompt: str, images: List[np.ndarray]) -> None:
        self.client = client
        self.prompt = prompt
        self.images = images

    def generate(self, prompt: str) -> str:
        return self.client.generate_report(prompt, self.images)
