# Model Card: LLaVA-Med 7B (BI-Mam Fine-Tuned)

## Model Details

- **Base model**: `microsoft/llava-med-7b`
- **Fine-tuning method**: QLoRA (4-bit quantization, LoRA rank=16, alpha=32, dropout=0.05)
- **Training datasets**: VinDr-Mammo (training split), DMID (training split, with audited labels)
- **Validation datasets**: VinDr-Mammo (validation split), DMID (validation split)
- **Test datasets**: VinDr-Mammo (test split), DMID (test split) — evaluated once per model/dataset combination
- **Training configuration**: 3 seeds (42, 123, 456), identical QLoRA hyperparameters across all models (INV-8)
- **Training epochs**: Up to 20 with early stopping (patience=3, metric=macro F1)
- **Optimizer**: AdamW 8-bit (bitsandbytes), learning rate=2e-4
- **Loss function**: Hybrid (0.5 × ClinicallyWeightedFocalLoss + 0.5 × QuadraticWeightedKappaLoss)
- **Classification head**: OrdinalBIRADSProbe (cumulative link model, 10-class BI-RADS schema)
- **Hardware used**: NVIDIA A4000 (16GB VRAM), 32GB RAM
- **Training time**: ~5 hours per seed per dataset (approximate; larger model than MedGemma)
- **Model version**: BI-Mam v1.0

## Intended Use

- Generate structured mammography reports from DICOM images.
- Assign BI-RADS assessment categories (complete 10-class schema: 0A, 0B, 0C, 1, 2, 3, 4A, 4B, 4C, 5).
- Provide uncertainty quantification via class-conditional conformal prediction sets.
- Support clinical decision-making as a radiologist assistant (second read or triage aid), NOT as an autonomous diagnostic system.

## Out-of-Scope Uses

- Autonomous diagnostic decision-making without radiologist review.
- Use outside the intended demographic scope (Vietnamese and Indian populations; generalization unvalidated).
- Processing of non-mammography imaging modalities.
- Direct clinical deployment without completing the full validation protocol.
- Multi-image prompt aggregation (MultiImageMILAggregator, Option B) is not yet implemented for this model in BI-Mam. The default pipeline uses sequential per-view calls (Option A) for all models.

## Evaluation Results

### VinDr-Mammo Test Set (Single Evaluation, Seed Mean ± Std)

| Metric | Value |
|--------|-------|
| Quadratic Weighted Kappa (BI-RADS) | *To be filled after evaluation* |
| Under-triage rate (4C/5 → ≤3) | *To be filled — explicitly reported, not suppressed* |
| Sensitivity @ 90% Specificity | *To be filled* |
| AUPRC (high-suspicion binary) | *To be filled* |
| ECE | *To be filled* |
| Brier score (high-suspicion) | *To be filled* |
| Density linear kappa | *To be filled* |
| Finding F1 (mass) | *To be filled* |
| Finding F1 (calcification) | *To be filled* |
| Finding F1 (asymmetry) | *To be filled* |
| Finding F1 (architectural distortion) | *To be filled* |
| Clinical BERTScore (SciBERT) | *To be filled* |
| Internal consistency rate | *To be filled* |
| Logical contradiction rate | *To be filled — must be <5% for safety clearance* |

### DMID Test Set (Single Evaluation, Seed Mean ± Std)

Same metrics as above, with additional notes on label confidence distribution from `data/audits/dmid_label_audit.csv`.

## Ethical Considerations

- **Demographic scope**: Performance on populations outside the training data (Vietnamese, Indian) is unknown.
- **Data bias**: Severe class imbalance addressed via focal loss and QWK, but not eliminated.
- **Human oversight**: Required. The system routes uncertain/high-suspicion cases to radiologists.
- **PHI handling**: All processing is local. No external API calls.

## Known Limitations

- **CoT compatibility**: LLaVA-Med does NOT support Chain-of-Thought in the BI-Mam pipeline. The prompt manager automatically omits CoT instructions for this model. This means the model does not provide intermediate reasoning steps, which may reduce interpretability compared to MedGemma or Qwen2.5-VL.
- **Multi-image support**: LLaVA-Med does not support multi-image prompts in the current BI-Mam implementation. The sequential per-view call approach (Option A) is used instead.
- **Context window**: 4K tokens. This is the smallest context window among the three models. Long reports with many RAG examples may exceed the budget. The TokenManager limits RAG examples to 2 for this model and prioritizes truncation of RAG over the base clinical instruction.
- **Ollama availability**: LLaVA-Med may not be available in the official Ollama registry. A custom Modelfile may be required. See `scripts/setup_ollama.sh` for the fallback workaround.

## How to Cite

Cite the BI-Mam paper, the original LLaVA-Med paper, and the datasets used.
