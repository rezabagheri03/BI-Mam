"""Stage 3: Loss Functions for BI-RADS Classification.

- ClinicallyWeightedFocalLoss: class-weighted focal loss
- QuadraticWeightedKappaLoss: differentiable QWK loss
- HybridLoss: weighted combination of both
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClinicallyWeightedFocalLoss(nn.Module):
    """Focal loss with class weights for imbalanced BI-RADS classes.

    Original VinDr-Mammo class counts (from paper): {1: 3331, 2: 1167, 3: 242, 4: 205, 5: 55}
    For the expanded 10-class schema, estimates are based on the known 5–15% recall rate.
    These estimates are approximations and should be updated with actual counts.
    """

    # Approximate class weights for 10-class schema (inverse frequency, normalized)
    # 0A, 0B, 0C are rare; 1 is most common; 4A/B/C and 5 are rare
    DEFAULT_CLASS_COUNTS = {
        "0A": 50,
        "0B": 30,
        "0C": 80,
        "1": 3331,
        "2": 1167,
        "3": 242,
        "4A": 70,
        "4B": 80,
        "4C": 55,
        "5": 55,
    }

    def __init__(self, gamma: float = 2.0, class_counts: dict = None, n_classes: int = 10) -> None:
        super().__init__()
        self.gamma = gamma
        self.n_classes = n_classes

        counts = class_counts if class_counts is not None else self.DEFAULT_CLASS_COUNTS
        # Compute alpha_t weights (inverse frequency, normalized)
        total = sum(counts.values())
        weights = {cls: total / (count * len(counts)) for cls, count in counts.items()}
        # Map to index order
        from src.stage3.ordinal_probe import OrdinalBIRADSProbe
        weight_tensor = torch.zeros(n_classes)
        for cls, w in weights.items():
            idx = OrdinalBIRADSProbe.NAME_TO_INDEX.get(cls, -1)
            if idx >= 0:
                weight_tensor[idx] = w
        # Normalize so max weight is 1.0
        weight_tensor = weight_tensor / weight_tensor.max()
        self.register_buffer("alpha", weight_tensor)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: [batch, n_classes] raw logits.
            targets: [batch] class indices.

        Returns:
            Scalar loss tensor.
        """
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # [batch]
        alpha_t = self.alpha[targets]  # [batch]
        focal_weight = (1 - pt) ** self.gamma
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        loss = alpha_t * focal_weight * ce_loss
        return loss.mean()


class QuadraticWeightedKappaLoss(nn.Module):
    """Differentiable Quadratic Weighted Kappa loss.

    Directly penalizes clinically distant predictions more than nearby ones.
    """

    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.n_classes = n_classes
        # Weight matrix W[i,j] = (i-j)^2 / (n_classes-1)^2
        indices = torch.arange(n_classes, dtype=torch.float32)
        diff = indices.unsqueeze(0) - indices.unsqueeze(1)  # [n_classes, n_classes]
        weight_matrix = (diff ** 2) / ((n_classes - 1) ** 2)
        self.register_buffer("weight_matrix", weight_matrix)

    def forward(self, predicted_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute QWK loss.

        Args:
            predicted_probs: [batch, n_classes] softmax probabilities.
            targets: [batch] class indices.

        Returns:
            Scalar loss tensor.
        """
        # One-hot encode targets
        target_onehot = F.one_hot(targets, num_classes=self.n_classes).float()  # [batch, n_classes]
        # Weighted sum for each sample: sum_j predicted_probs[j] * W[true, j]
        weights = self.weight_matrix[targets]  # [batch, n_classes]
        loss = (predicted_probs * weights).sum(dim=1).mean()
        return loss


class HybridLoss(nn.Module):
    """Weighted combination of focal loss and QWK loss.

    Configurable balance via configs/training.yaml.
    """

    def __init__(self, focal_weight: float = 0.5, qwk_weight: float = 0.5, n_classes: int = 10, gamma: float = 2.0) -> None:
        super().__init__()
        self.focal = ClinicallyWeightedFocalLoss(gamma=gamma, n_classes=n_classes)
        self.qwk = QuadraticWeightedKappaLoss(n_classes=n_classes)
        self.focal_weight = focal_weight
        self.qwk_weight = qwk_weight
        assert abs(focal_weight + qwk_weight - 1.0) < 1e-6, "Loss weights must sum to 1.0"

    def forward(self, logits: torch.Tensor, predicted_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute hybrid loss.

        Args:
            logits: [batch, n_classes] raw logits (for focal loss).
            predicted_probs: [batch, n_classes] softmax probabilities (for QWK loss).
            targets: [batch] class indices.

        Returns:
            Scalar loss tensor.
        """
        focal_loss = self.focal(logits, targets)
        qwk_loss = self.qwk(predicted_probs, targets)
        return self.focal_weight * focal_loss + self.qwk_weight * qwk_loss
