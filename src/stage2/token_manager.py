"""Stage 2: Model-Aware Prompt Manager.

Builds prompts respecting per-model token budgets, CoT compatibility, and RAG limits.
Uses string.Template instead of str.format() to avoid crashes with JSON-containing CoT.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from string import Template

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ModelAwarePromptManager:
    """Builds prompts tailored to each model's capabilities and token budget."""

    def __init__(self, models_config_path: Path = Path("configs/models.yaml")) -> None:
        self.models_config_path = Path(models_config_path)
        self._config: Optional[Dict] = None
        self._tokenizers: Dict[str, Any] = {}

    def _load_config(self) -> Dict:
        if self._config is None:
            with open(self.models_config_path) as f:
                self._config = yaml.safe_load(f)
        return self._config

    def _get_tokenizer(self, model_name: str) -> Any:
        """Lazy-load and cache tokenizer for a model."""
        if model_name not in self._tokenizers:
            from transformers import AutoTokenizer
            cfg = self._load_config()["models"][model_name]
            hf_id = cfg.get("huggingface_model_id")
            try:
                self._tokenizers[model_name] = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
            except Exception as e:
                logger.warning(f"Could not load tokenizer for {model_name} ({e}). Using whitespace split fallback.")
                self._tokenizers[model_name] = None
        return self._tokenizers[model_name]

    def estimate_tokens(self, text: str, model_name: str) -> int:
        """Estimate token count for text using model's tokenizer."""
        tokenizer = self._get_tokenizer(model_name)
        if tokenizer is None:
            # Fallback: approximate 1 token ≈ 4 characters for English text
            return len(text) // 4 + 1
        return len(tokenizer.encode(text, add_special_tokens=False))

    def build_prompt(
        self,
        model_name: str,
        geometry_code: str,
        rag_examples: List[Dict[str, str]],
        stage0_result: Any,
        cot_style: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a complete prompt for the given model.

        Args:
            model_name: Key from models.yaml (e.g., 'medgemma_4b').
            geometry_code: Geometry code from DynamicPromptSelector.
            rag_examples: Retrieved RAG cases to include.
            stage0_result: Stage0Result object.
            cot_style: Override CoT style (optional).

        Returns:
            Dictionary with:
                - prompt: final assembled prompt string
                - metadata: dict with final token count, n_rag_examples, cot_included, truncation_warnings
        """
        config = self._load_config()["models"][model_name]
        context_window = config.get("context_window", 4096)
        max_new_tokens = config.get("max_new_tokens", 512)
        cot_compatible = config.get("cot_compatible", False)
        cot_format = config.get("cot_format")
        rag_k_max = config.get("rag_k_max", 5)

        # Load base prompt template
        from src.stage2.dynamic_prompt_selector import DynamicPromptSelector
        selector = DynamicPromptSelector()
        base_prompt = selector.get_prompt(geometry_code)

        token_budget = context_window - max_new_tokens - 50  # 50-token safety margin
        current_prompt = base_prompt
        warnings: List[str] = []

        # Add Stage 0 instruction if present
        step0_instruction = ""
        if stage0_result is not None and getattr(stage0_result, "step0_prompt", None):
            step0_instruction = stage0_result.step0_prompt

        # Add CoT instructions only if compatible
        cot_instruction = ""
        cot_included = False
        if cot_compatible:
            cot_path = Path("configs/prompts/cot_steps.yaml")
            if cot_path.exists():
                with open(cot_path) as f:
                    cot_data = yaml.safe_load(f)
                if cot_format == "structured_json":
                    cot_instruction = json.dumps({
                        "chain_of_thought": [
                            "completeness_assessment",
                            "global_assessment",
                            "detailed_analysis",
                            "bilateral_comparison",
                            "density_assessment",
                            "birads_synthesis"
                        ],
                        "instructions": "Fill in the JSON fields for each step."
                    })
                elif cot_format == "free_text":
                    cot_instruction = cot_data.get("template", "")
                else:
                    cot_instruction = cot_data.get("template", "")
                cot_included = True

        # Add RAG examples up to model limit
        rag_instruction = ""
        n_rag = 0
        for ex in rag_examples[:rag_k_max]:
            ex_text = f"Example (BI-RADS {ex.get('birads_class', 'N/A')}): {ex.get('report_text', '')[:300]}\n"
            if self.estimate_tokens(current_prompt + rag_instruction + ex_text, model_name) < token_budget * 0.8:
                rag_instruction += ex_text
                n_rag += 1
            else:
                break

        if len(rag_examples) > n_rag:
            warnings.append(f"RAG examples truncated from {len(rag_examples)} to {n_rag} due to token budget")

        # Assemble prompt using string.Template to avoid format-string crashes with JSON braces
        # Replace template variables with safe string.Template syntax
        template = Template(base_prompt)
        final_prompt = template.safe_substitute(
            rag_examples=rag_instruction if rag_instruction else "No RAG examples included.",
            step0_instruction=step0_instruction if step0_instruction else "",
            cot_instruction=cot_instruction if cot_instruction else "",
        )

        final_tokens = self.estimate_tokens(final_prompt, model_name)

        # If still over budget, trim CoT first (never trim base clinical instruction)
        if final_tokens > token_budget and cot_included:
            warnings.append("CoT instructions truncated to fit token budget")
            cot_short = "[CoT instructions truncated due to token budget]"
            final_prompt = template.safe_substitute(
                rag_examples=rag_instruction if rag_instruction else "No RAG examples included.",
                step0_instruction=step0_instruction if step0_instruction else "",
                cot_instruction=cot_short,
            )
            final_tokens = self.estimate_tokens(final_prompt, model_name)
            cot_included = False

        if final_tokens > token_budget:
            warnings.append(f"Prompt may exceed token budget: {final_tokens} > {token_budget}")

        return {
            "prompt": final_prompt,
            "metadata": {
                "final_token_count": final_tokens,
                "n_rag_examples": n_rag,
                "cot_included": cot_included,
                "truncation_warnings": warnings,
                "token_budget": token_budget,
                "context_window": context_window,
            },
        }
