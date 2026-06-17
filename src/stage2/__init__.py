"""Stage 2: RAG and Dynamic Prompting.

Includes:
- MammoCLIP/BiomedCLIP embedding pipeline
- Clinically conditional MMR retriever
- Dynamic prompt selector based on geometry
- Model-aware prompt manager with token budgeting
- Constrained JSON decoding wrapper
"""

import json
from typing import Any, Dict, Type, TypeVar

from pydantic import BaseModel

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


def constrained_json_decode(prompt: str, schema_class: Type[T], vlm_client: Any) -> T:
    """Constrained JSON decoding wrapper.

    Uses the `outlines` library if available; otherwise falls back to
    unconstrained generation + regex JSON extraction + Pydantic validation.

    Args:
        prompt: The prompt to send to the VLM.
        schema_class: Pydantic model class to validate against.
        vlm_client: VLM client with a generate method.

    Returns:
        Validated instance of schema_class.
    """
    method_used = "outlines"
    try:
        import outlines
        from outlines import models, generate

        # Attempt to use Outlines for constrained generation
        # Note: Outlines may not be compatible with all backends (e.g., Ollama)
        # This is a best-effort implementation.
        model = models.transformers(vlm_client.hf_model_name)
        generator = generate.json(model, schema_class)
        result = generator(prompt)
        logger.info("Constrained decoding: used Outlines library")
        return schema_class(**result)
    except Exception as e:
        logger.warning(f"Outlines constrained decoding failed ({e}). Falling back to regex + Pydantic.")
        method_used = "regex_fallback"

    # Fallback: generate unconstrained text, extract first JSON block, validate with Pydantic
    raw_text = vlm_client.generate(prompt)
    import re

    # Extract first JSON object
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in VLM response. Raw text: {raw_text[:500]}")

    json_str = match.group(0)
    # Try to fix common truncation issues
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError:
        # Attempt to balance braces
        open_count = json_str.count("{")
        close_count = json_str.count("}")
        if open_count > close_count:
            json_str += "}" * (open_count - close_count)
        parsed = json.loads(json_str)

    logger.info(f"Constrained decoding: used {method_used}")
    return schema_class(**parsed)
