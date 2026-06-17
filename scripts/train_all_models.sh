#!/usr/bin/env bash
# Train all BI-Mam models across all seeds using QLoRA fine-tuning
# Requires: preprocessed datasets, MLflow server running, GPU available

set -euo pipefail

PYTHON="python"

echo "=========================================="
echo "BI-Mam Model Training Pipeline"
echo "=========================================="

# Check prerequisites
if ! command -v nvidia-smi &> /dev/null; then
    echo "WARNING: nvidia-smi not found. GPU may not be available. Training on CPU will be extremely slow."
fi

if ! curl -s http://localhost:5000 >/dev/null 2>&1; then
    echo "WARNING: MLflow server not detected at localhost:5000. Metrics may not be logged."
fi

echo ""
echo "Models to train: medgemma_4b, llava_med_7b, qwen25_vl_7b"
echo "Seeds: 42, 123, 456"
echo ""

# Placeholder: actual training requires Python runner script
# In practice, the training entrypoint would be:
#   python -m src.stage3.training --model medgemma_4b --seed 42
# repeated for all 3 models × 3 seeds = 9 total runs.

echo "NOTE: This is a placeholder script. The full training implementation requires:"
echo "  1. PyTorch DataLoader with custom Dataset class that tokenizes prompts + images"
echo "  2. QLoRA configuration loaded from configs/training.yaml and configs/models.yaml"
echo "  3. OrdinalBIRADSProbe attached to each model's hidden state output"
echo "  4. HybridLoss (Focal + QWK) and validation macro-F1 early stopping"
echo "  5. MLflow logging of all metrics per step and per epoch"
echo "  6. Checkpoint saving to src/stage3/checkpoints/{model_name}_seed{seed}.pth"
echo "  7. Test set INVARIANT: never use test split during training (INV-1)"
echo ""

for MODEL in medgemma_4b llava_med_7b qwen25_vl_7b; do
    for SEED in 42 123 456; do
        echo "  - [PLANNED] Training ${MODEL} with seed ${SEED}"
    done
done

echo ""
echo "Training placeholder complete. Implement src.stage3.training.BIMamTrainer.train_all_models() for automated execution."
