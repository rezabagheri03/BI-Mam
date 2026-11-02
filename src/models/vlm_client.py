"""VLM Client with dual-mode operation: Ollama for generation, HuggingFace for hidden states.

Includes rate limiting, retry with exponential backoff, and base64 image encoding for Ollama.
Adapted for 12GB VRAM: sequential model loading, CPU offloading for HF models.
"""

import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
from PIL import Image

from src.models import load_auto_vlm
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
        """Lazy-load HuggingFace model and processor for hidden state extraction.
        
        12GB VRAM optimization: uses CPU offloading if GPU memory is tight.
        """
        hf_id = self._get_hf_model_id()
        if self._hf_model is None or self._hf_model_id != hf_id:
            logger.info(f"Loading HuggingFace model {hf_id} for hidden state extraction")
            model_cls, AutoProcessor = load_auto_vlm()
            # 12GB VRAM: use device_map="auto" with max_memory limit to avoid OOM
            max_memory = {0: "8GiB", "cpu": "30GiB"} if torch.cuda.is_available() else None
            self._hf_model = model_cls.from_pretrained(
                hf_id,
                device_map="auto" if max_memory is None else "auto",
                max_memory=max_memory,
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

    def get_hidden_state_from_prompt(
        self,
        prompt: str,
        images: List[np.ndarray],
        model_name: Optional[str] = None,
    ) -> torch.Tensor:
        """Extract hidden state from a prompt and images using HuggingFace model.
        
        Convenience wrapper that tokenizes the prompt+images then extracts hidden state.
        12GB VRAM: processes in single batch of size 1.
        """
        model, processor = self._load_hf_model()
        
        # Prepare images
        pil_images = []
        for img in images:
            if img.ndim == 2:
                img_uint8 = (img * 255).astype(np.uint8)
                pil_images.append(Image.fromarray(img_uint8).convert("RGB"))
            else:
                pil_images.append(Image.fromarray((img * 255).astype(np.uint8)).convert("RGB"))
        
        # Process with processor
        inputs = processor(
            text=prompt,
            images=pil_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        
        # Move to device
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        return self.get_hidden_state(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask", torch.ones_like(inputs["input_ids"])),
            pixel_values=inputs.get("pixel_values", None),
            model_name=model_name,
        )

    def generate_structured(
        self,
        prompt: str,
        images: List[np.ndarray],
        schema_class: Any,
        model_name: Optional[str] = None,
        max_retries: int = 2,
    ) -> Any:
        """Generate structured JSON output using Ollama's native format:json (Solution #11A).

        Falls back to Pydantic validation + repair prompt on failure (Solution #11B).
        Uses outlines only as last resort (Solution #11 kept as fallback).

        Args:
            prompt: Text prompt.
            images: List of numpy image arrays.
            schema_class: Pydantic model class to validate against.
            model_name: Override model name.
            max_retries: Number of repair prompt retries before giving up.

        Returns:
            Validated instance of schema_class.
        """
        import json
        model = model_name or self.model_name
        tag = self._get_ollama_tag()
        schema_json = schema_class.model_json_schema()

        structured_prompt = (
            f"{prompt}\n\n"
            "You MUST respond with valid JSON matching this schema:\n"
            f"```json\n{json.dumps(schema_json, indent=2)}\n```"
        )

        max_retries_total = 3
        delays = [1, 2, 4]

        for attempt in range(max_retries_total):
            try:
                payload = {
                    "model": tag,
                    "prompt": structured_prompt if attempt == 0 else repair_prompt,
                    "images": [self._encode_image(img) for img in images],
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0.2,
                        "num_predict": 2048,
                    },
                }

                resp = requests.post(f"{self.ollama_host}/api/generate", json=payload, timeout=180)
                resp.raise_for_status()
                data = resp.json()
                raw_text = data.get("response", "")

                # Parse and validate
                parsed = self._extract_json(raw_text)
                result = schema_class(**parsed)
                logger.info(f"Structured generation succeeded (attempt {attempt + 1})")
                return result

            except Exception as e:
                logger.warning(f"Structured generation attempt {attempt + 1} failed: {e}")
                if attempt < max_retries_total - 1:
                    # Build repair prompt with validation error
                    repair_prompt = (
                        f"Your previous output failed validation with error:\n{str(e)}\n\n"
                        f"Please correct your response and return valid JSON matching the schema:\n"
                        f"```json\n{json.dumps(schema_json, indent=2)}\n```"
                    )
                    time.sleep(delays[attempt] + np.random.uniform(0, 1))

        # Last resort: try outlines
        logger.warning("All native JSON attempts failed. Trying outlines as last resort.")
        try:
            from src.stage2 import constrained_json_decode
            decode_wrapper = _VLMDecodeWrapper(self, prompt, images)
            return constrained_json_decode(prompt, schema_class, decode_wrapper)
        except Exception as e:
            raise RuntimeError(f"Structured generation failed after all retries: {e}")

    def _extract_json(self, text: str) -> Dict:
        """Extract the first valid JSON object from text."""
        import re
        import json
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object found in response: {text[:500]}")
        json_str = match.group(0)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            # Attempt to balance braces
            open_count = json_str.count("{")
            close_count = json_str.count("}")
            if open_count > close_count:
                json_str += "}" * (open_count - close_count)
            return json.loads(json_str)


class _VLMDecodeWrapper:
    """Thin wrapper so constrained_json_decode can call generate()."""

    def __init__(self, client: VLMClient, prompt: str, images: List[np.ndarray]) -> None:
        self.client = client
        self.prompt = prompt
        self.images = images

    def generate(self, prompt: str) -> str:
        return self.client.generate_report(prompt, self.images)
