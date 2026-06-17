"""Tests for Stage 3: Classification and Training."""

import numpy as np
import pytest
pytest.importorskip("torch")  # Skip entire module if PyTorch is not available
import torch

from src.stage3.ordinal_probe import OrdinalBIRADSProbe
from src.stage3.loss_functions import ClinicallyWeightedFocalLoss, QuadraticWeightedKappaLoss, HybridLoss
from src.stage3.qlora_config import QLoRAConfigManager


def test_ordinal_probe_mapping():
    assert OrdinalBIRADSProbe.N_CLASSES == 10
    assert OrdinalBIRADSProbe.NAME_TO_INDEX["5"] == 9
    assert OrdinalBIRADSProbe.INDEX_TO_NAME[0] == "0A"


def test_ordinal_probe_forward():
    probe = OrdinalBIRADSProbe(hidden_dim=256)
    hidden = torch.randn(4, 256)
    output = probe(hidden)
    probs = output["class_probabilities"]
    assert probs.shape == (4, 10)
    assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5)
    assert output["predicted_class"].shape == (4,)


def test_ordinal_probe_monotonicity():
    probe = OrdinalBIRADSProbe(hidden_dim=8)
    hidden = torch.randn(2, 8)
    output = probe(hidden)
    thresholds = output["thresholds"]
    # Check monotonic increase (with epsilon allowance)
    diffs = np.diff(thresholds.cpu().detach().numpy())
    assert np.all(diffs >= -1e-6)


def test_ordinal_birads_to_index():
    labels = ["0A", "1", "4C", "5"]
    indices = OrdinalBIRADSProbe.birads_to_index(labels)
    expected = torch.tensor([0, 3, 8, 9], dtype=torch.long)
    assert torch.equal(indices, expected)


def test_clinically_weighted_focal_loss():
    loss_fn = ClinicallyWeightedFocalLoss(n_classes=10)
    logits = torch.randn(8, 10)
    targets = torch.randint(0, 10, (8,))
    loss = loss_fn(logits, targets)
    assert loss.item() >= 0


def test_qwk_loss():
    loss_fn = QuadraticWeightedKappaLoss(n_classes=10)
    probs = torch.softmax(torch.randn(8, 10), dim=1)
    targets = torch.randint(0, 10, (8,))
    loss = loss_fn(probs, targets)
    assert loss.item() >= 0


def test_hybrid_loss():
    loss_fn = HybridLoss(n_classes=10, focal_weight=0.5, qwk_weight=0.5)
    logits = torch.randn(8, 10)
    probs = torch.softmax(logits, dim=1)
    targets = torch.randint(0, 10, (8,))
    loss = loss_fn(logits, probs, targets)
    assert loss.item() >= 0


def test_qlora_config_manager():
    manager = QLoRAConfigManager()
    bnb = manager.get_bnb_config()
    assert bnb is not None


def test_lora_config_per_model():
    manager = QLoRAConfigManager()
    for model_name in ["medgemma_4b", "llava_med_7b", "qwen25_vl_7b"]:
        lora_cfg = manager.get_lora_config(model_name)
        assert lora_cfg is not None
        assert lora_cfg.r == 16


def test_train_invariant_no_test_set():
    """Ensure test_loader cannot be passed to training."""
    from src.stage3.training import BIMamTrainer
    trainer = BIMamTrainer()
    # Dummy loader
    dummy_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.zeros(1, 1)))
    with pytest.raises(AssertionError):
        trainer.train("medgemma_4b", dummy_loader, dummy_loader, seed=42, test_loader=dummy_loader)
