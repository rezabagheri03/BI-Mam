"""Stage 3: Ordinal BI-RADS Probe.

Cumulative Link Model (proportional odds with neural features) for BI-RADS classification.
Maps 10 BI-RADS classes to ordinal indices and enforces monotonicity via softplus + cumsum.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalBIRADSProbe(nn.Module):
    """Cumulative Link Model for ordinal BI-RADS classification.

    Classes: {0A, 0B, 0C, 1, 2, 3, 4A, 4B, 4C, 5} → indices {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
    """

    CLASS_NAMES = ["0A", "0B", "0C", "1", "2", "3", "4A", "4B", "4C", "5"]
    N_CLASSES = 10

    # Class-level bidirectional mappings
    NAME_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    INDEX_TO_NAME = {idx: name for idx, name in enumerate(CLASS_NAMES)}

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        # Linear layer: hidden_dim → 1 (single logit)
        self.linear = nn.Linear(hidden_dim, 1)
        # n_classes - 1 = 9 learnable threshold parameters (raw values)
        self.raw_thresholds = nn.Parameter(torch.zeros(self.N_CLASSES - 1))

    def forward(self, hidden_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            hidden_state: Tensor of shape [batch, hidden_dim].

        Returns:
            Dictionary with:
                - class_probabilities: [batch, 10]
                - predicted_class: [batch]
                - predicted_birads: list of BI-RADS string labels
                - cumulative_probabilities: [batch, 9]
        """
        # Single logit per sample
        logit = self.linear(hidden_state)  # [batch, 1]

        # Monotonicity-constrained thresholds: softplus then cumulative sum
        positive_parts = F.softplus(self.raw_thresholds)  # [9]
        thresholds = torch.cumsum(positive_parts, dim=0)  # [9]
        # Ensure thresholds are strictly increasing by adding small epsilon
        eps = 1e-6
        thresholds = thresholds + torch.arange(self.N_CLASSES - 1, device=thresholds.device) * eps

        # Cumulative probabilities: P(Y ≤ k) = sigmoid(θ_k - logit)
        # thresholds [9], logit [batch, 1]
        cum_logits = thresholds.unsqueeze(0) - logit  # [batch, 9]
        cumulative_probs = torch.sigmoid(cum_logits)  # [batch, 9]

        # Class probabilities: P(Y = k) = P(Y ≤ k) - P(Y ≤ k-1)
        # P(Y ≤ -1) = 0, P(Y ≤ 9) = 1
        zeros = torch.zeros(cumulative_probs.size(0), 1, device=cumulative_probs.device)
        ones = torch.ones(cumulative_probs.size(0), 1, device=cumulative_probs.device)
        padded = torch.cat([zeros, cumulative_probs, ones], dim=1)  # [batch, 11]
        class_probs = padded[:, 1:] - padded[:, :-1]  # [batch, 10]

        # The class probabilities derived from cumulative differences telescope to exactly 1.0
        # (padded with 0.0 and 1.0), so no additional normalization is needed.
        # Clamp to avoid log(0) for downstream focal loss computation.
        class_probs = torch.clamp(class_probs, min=1e-8, max=1.0)

        predicted_class = class_probs.argmax(dim=1)  # [batch]
        predicted_birads = [self.INDEX_TO_NAME[int(idx)] for idx in predicted_class.cpu().tolist()]

        # Surrogate logits for cross-entropy / focal loss: log of class probabilities.
        # Since class_probs already sum to 1, F.softmax(log(class_probs)) = class_probs,
        # making F.cross_entropy(log(class_probs), target) = -log(class_probs[target]),
        # which is the correct negative log-likelihood.
        logits = torch.log(class_probs)

        return {
            "class_probabilities": class_probs,
            "logits": logits,
            "predicted_class": predicted_class,
            "predicted_birads": predicted_birads,
            "cumulative_probabilities": cumulative_probs,
            "thresholds": thresholds,
        }

    @staticmethod
    def get_hidden_state(vlm_model, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        """Extract final hidden state from VLM's last layer.

        Note: This requires HuggingFace inference, not Ollama.
        """
        with torch.no_grad():
            outputs = vlm_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                output_hidden_states=True,
            )
            # Use last hidden state of the final token
            hidden_states = outputs.hidden_states[-1]  # [batch, seq_len, hidden_dim]
            # Extract last token position (or mean pool if preferred)
            last_token_hidden = hidden_states[:, -1, :]  # [batch, hidden_dim]
        return last_token_hidden

    @staticmethod
    def birads_to_index(labels: List[str]) -> torch.Tensor:
        """Convert BI-RADS string labels to ordinal indices."""
        return torch.tensor([OrdinalBIRADSProbe.NAME_TO_INDEX.get(lbl, -1) for lbl in labels], dtype=torch.long)

    @staticmethod
    def index_to_birads(indices: torch.Tensor) -> List[str]:
        """Convert ordinal indices to BI-RADS string labels."""
        return [OrdinalBIRADSProbe.INDEX_TO_NAME.get(int(idx), "UNKNOWN") for idx in indices.tolist()]
