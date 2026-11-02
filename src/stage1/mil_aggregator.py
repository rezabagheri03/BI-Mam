"""MIL (Multiple Instance Learning) Aggregators for multi-view mammography.

Implements three options:
- Option A: Sequential VLM Calls (default) — now with actual VLM calls
- Option B: Multi-Image Prompt (stub)
- Option C: Attention MIL (full implementation)
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class SequentialMILAggregator:
    """Option A — Sequential VLM Calls (default).

    Makes one VLM call per view, then a final synthesis call.
    """

    # Map from StudyLoader view key to geometry code for prompt lookup
    _VIEW_TO_GEOMETRY = {
        "right_mlo": "single_view_mlo_right",
        "left_mlo": "single_view_mlo_left",
        "right_cc": "single_view_cc_right",
        "left_cc": "single_view_cc_left",
    }

    def __init__(self, vlm_client: Any, prompt_selector: Any) -> None:
        self.vlm_client = vlm_client
        self.prompt_selector = prompt_selector

    def aggregate(self, views_dict: Dict[str, any], patient_id: str, model_name: Optional[str] = None) -> Dict:
        """Run sequential VLM calls per view and synthesize.

        Args:
            views_dict: Study views from StudyLoader.
            patient_id: Patient identifier.
            model_name: Optional model name override for VLM calls.

        Returns:
            Dictionary with per-view findings, synthesis, driving view, and orthogonal confirmation.
        """
        views = views_dict.get("views", views_dict)
        per_view_findings = {}
        view_importance_scores = {}

        for view_name, view_data in views.items():
            # Build view-specific prompt and call VLM
            geometry_code = self._VIEW_TO_GEOMETRY.get(view_name, view_name)
            try:
                prompt = self.prompt_selector.get_prompt(geometry_code)
            except Exception:
                # Fallback: use the view name itself if no matching prompt exists
                prompt = f"Analyze the {view_name} mammography view."

            # Call VLM with the actual image if client is available
            image = view_data.get("pixel_array")
            vlm_response = ""
            if self.vlm_client is not None and image is not None and model_name is not None:
                try:
                    vlm_response = self.vlm_client.generate_report(prompt, [image], model_name=model_name)
                except Exception as e:
                    logger.warning(f"VLM call failed for {view_name}: {e}")
                    vlm_response = f"[VLM unavailable for {view_name}]"

            per_view_findings[view_name] = {
                "view": view_name,
                "findings": vlm_response,
                "prompt": prompt,
            }
            # Simple heuristic: longer response = more findings = higher importance
            view_importance_scores[view_name] = min(1.0, len(vlm_response) / 1000.0)

        # Determine driving view: the one with the most significant findings
        driving_view = None
        if view_importance_scores:
            driving_view = max(view_importance_scores, key=view_importance_scores.get)

        # Synthesis VLM call
        synthesis_prompt = (
            "Synthesize the following per-view findings.\n\n"
            + "\n\n".join(f"{k}: {v['findings']}" for k, v in per_view_findings.items())
            + "\n\n"
            "Which view drove this finding? Is the finding confirmed in the orthogonal projection?"
        )
        synthesis_response = ""
        if self.vlm_client is not None and model_name is not None:
            try:
                # Use all view images for synthesis
                all_images = [v["pixel_array"] for v in views.values() if "pixel_array" in v]
                synthesis_response = self.vlm_client.generate_report(synthesis_prompt, all_images, model_name=model_name)
            except Exception as e:
                logger.warning(f"Synthesis VLM call failed: {e}")
                synthesis_response = "[Synthesis VLM unavailable]"

        synthesis = {
            "per_view_findings": per_view_findings,
            "synthesis_findings": synthesis_response,
            "driving_view": driving_view,
            "orthogonal_confirmation": False,  # To be parsed from synthesis response
            "synthesis_prompt": synthesis_prompt,
        }
        return synthesis


class MultiImageMILAggregator:
    """Option B — Multi-Image Prompt (stub).

    Requires multi-image VLM support (MedGemma, Qwen2.5-VL).
    Stub implementation — raises NotImplementedError.
    """

    def __init__(self, vlm_client: Any) -> None:
        self.vlm_client = vlm_client

    def aggregate(self, views_dict: Dict[str, any], patient_id: str) -> Dict:
        """Stub: multi-image prompt aggregation not yet implemented."""
        raise NotImplementedError(
            "MultiImageMILAggregator is a stub. Multi-image VLM support is required. "
            "Models that support this: MedGemma, Qwen2.5-VL. "
            "Implement by sending all view images in a single prompt with the four_view_composite template."
        )


class AttentionMILAggregator(nn.Module):
    """Option C — Attention MIL (full implementation as described in paper).

    Uses nn.MultiheadAttention to aggregate view embeddings.
    """

    def __init__(self, embed_dim: int, num_classes: int, num_heads: int = 8) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, view_embeddings: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            view_embeddings: Tensor of shape [batch, n_views, embed_dim].

        Returns:
            Dictionary with:
                - class_probabilities: [batch, n_classes]
                - attention_weights: [batch, n_views]
                - driving_view_identification: [batch]
                - view_importance_scores: [batch, n_views]
        """
        batch_size, n_views, _ = view_embeddings.shape

        # Self-attention over views
        attn_output, attn_weights = self.attention(view_embeddings, view_embeddings, view_embeddings)
        # attn_weights shape: [batch, n_views, n_views] — average over query dim
        view_importance = attn_weights.mean(dim=1)  # [batch, n_views]

        # Pool: use attention-weighted sum
        pooled = (attn_output * view_importance.unsqueeze(-1)).sum(dim=1)  # [batch, embed_dim]

        logits = self.classifier(pooled)
        class_probs = torch.softmax(logits, dim=1)

        driving_view = view_importance.argmax(dim=1)

        return {
            "class_probabilities": class_probs,
            "attention_weights": attn_weights,
            "driving_view_identification": driving_view,
            "view_importance_scores": view_importance,
        }

    def aggregate(self, view_embeddings: np.ndarray, patient_id: str) -> Dict:
        """Aggregate view embeddings and return structured results.

        Args:
            view_embeddings: numpy array of shape [n_views, embed_dim].
            patient_id: Patient identifier.

        Returns:
            Structured dictionary with per-view findings, synthesis, and driving view.
        """
        tensor = torch.from_numpy(view_embeddings).unsqueeze(0).float()
        with torch.no_grad():
            output = self.forward(tensor)

        probs = output["class_probabilities"].cpu().numpy()[0]
        driving = int(output["driving_view_identification"].cpu().numpy()[0])
        importance = output["view_importance_scores"].cpu().numpy()[0]

        view_names = ["right_cc", "left_cc", "right_mlo", "left_mlo"]
        per_view = {}
        for i, score in enumerate(importance):
            name = view_names[i] if i < len(view_names) else f"view_{i}"
            per_view[name] = {
                "view": name,
                "importance_score": float(score),
                "findings": [],  # Populated elsewhere
            }

        return {
            "per_view_findings": per_view,
            "synthesis_findings": [],
            "driving_view": view_names[driving] if driving < len(view_names) else f"view_{driving}",
            "orthogonal_confirmation": False,  # To be set by synthesis logic
            "class_probabilities": probs.tolist(),
            "view_importance_scores": importance.tolist(),
        }


def create_mil_aggregator(option: str, **kwargs: Any) -> Any:
    """Factory function to create the appropriate MIL aggregator.

    Args:
        option: 'A' (Sequential), 'B' (Multi-Image), or 'C' (Attention).
        **kwargs: Passed to aggregator constructor.

    Returns:
        Aggregator instance.
    """
    option = option.upper()
    if option == "A":
        # Only pass vlm_client and prompt_selector
        valid_keys = {"vlm_client", "prompt_selector"}
        filtered = {k: v for k, v in kwargs.items() if k in valid_keys}
        return SequentialMILAggregator(**filtered)
    elif option == "B":
        valid_keys = {"vlm_client"}
        filtered = {k: v for k, v in kwargs.items() if k in valid_keys}
        return MultiImageMILAggregator(**filtered)
    elif option == "C":
        valid_keys = {"embed_dim", "num_classes"}
        filtered = {k: v for k, v in kwargs.items() if k in valid_keys}
        return AttentionMILAggregator(**filtered)
    else:
        raise ValueError(f"Unknown MIL option: {option}. Choose A, B, or C.")
