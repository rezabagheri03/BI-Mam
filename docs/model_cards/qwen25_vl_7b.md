# Model Card: Qwen2.5-VL 7B (BI-Mam Fine-Tuned)

## Model Details

- **Base model**: `Qwen/Qwen2.5-VL-7B-Instruct`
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
- **Training time**: ~5 hours per seed per dataset (approximate)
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

- **Demographic scope**: Training data is from Vietnamese (VinDr-Mammo) and Indian (DMID) populations. Performance on other populations is unknown and should not be assumed equivalent.
- **Data bias**: Severe class imbalance is mitigated via focal loss and QWK loss, but not eliminated. Performance on rare classes (BI-RADS 5, n≈55) is inherently limited by sample size.
- **Human oversight**: The system is designed to route uncertain or high-suspicion cases to human review. It is not a replacement for radiologist interpretation.
- **Transparency**: All outputs include uncertainty prediction sets, driving view attribution, and provenance metadata (model name, prompt template, RAG examples used, CoT used flag).
- **PHI handling**: All processing is local. No patient data is transmitted to external services.

## Known Limitations

- **CoT compatibility**: Qwen2.5-VL supports structured JSON Chain-of-Thought (not free-text). The prompt manager uses a JSON schema for CoT steps. This requires the model to output structured reasoning, which may be less flexible than free-text but is more amenable to automated parsing and validation.
- **Multi-image support**: Qwen2.5-VL supports multi-image prompts. However, the BI-Mam default pipeline uses Option A (sequential per-view calls) for consistency across all three models. Multi-image prompting (Option B) is stubbed and may be enabled in future versions.
- **Context window**: 32K tokens. This is larger than LLaVA-Med but smaller than MedGemma. The TokenManager allows up to 5 RAG examples for this model (vs. 10 for MedGemma, 2 for LLaVA-Med).
- **Ollama availability**: Qwen2.5-VL is expected to be available in the Ollama registry. If not, follow the same Modelfile workaround as documented for LLaVA-Med in `scripts/setup_ollama.sh`.

## How to Cite

If you use this model in research, please cite the BI-Mam paper, the original Qwen2.5-VL paper, and the datasets used (VinDr-Mammo, DMID).

## Contact

For questions about this model card or the BI-Mam system, refer to the project repository or the clinical validation protocol.
