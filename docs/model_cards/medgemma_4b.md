# Model Card: MedGemma 4B (BI-Mam Fine-Tuned)

## Model Details

- **Base model**: `google/medgemma-4b-pt`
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
- **Training time**: ~4 hours per seed per dataset (approximate)
- **Model version**: BI-Mam v1.0

## Intended Use

- Generate structured mammography reports from DICOM images.
- Assign BI-RADS assessment categories (complete 10-class schema: 0A, 0B, 0C, 1, 2, 3, 4A, 4B, 4C, 5).
- Provide uncertainty quantification via class-conditional conformal prediction sets.
- Support clinical decision-making as a radiologist assistant (second read or triage aid), NOT as an autonomous diagnostic system.

## Out-of-Scope Uses

- Autonomous diagnostic decision-making without radiologist review.
- Use outside the intended demographic scope (Vietnamese and Indian populations; generalization unvalidated).
- Processing of non-mammography imaging modalities (e.g., chest X-ray, CT, MRI).
- Direct clinical deployment without completing the full validation protocol documented in `docs/clinical_validation_protocol.md`.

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

- **Demographic scope**: VinDr-Mammo is from Vietnamese patients; DMID is from Indian patients. Performance on other populations is unknown and may differ.
- **Data bias**: Class imbalance is severe (BI-RADS 1: ~3331, BI-RADS 5: ~55). Focal loss and QWK loss are used to mitigate but do not eliminate this bias.
- **Human oversight**: The system is designed to route uncertain or high-suspicion cases to human review. It is not a replacement for radiologist interpretation.
- **Transparency**: All predictions include uncertainty sets, driving view attribution, and provenance metadata (model name, prompt template, RAG examples used).
- **PHI handling**: All processing is local. No patient data is transmitted to external APIs.

## Known Limitations

See `KNOWN_LIMITATIONS.md` for the full list. Model-specific limitations include:
- **CoT compatibility**: MedGemma supports free-text Chain-of-Thought, but CoT output is not independently validated for clinical correctness.
- **Multi-image support**: MedGemma can process multiple images in a single prompt, but the default pipeline uses Option A (sequential per-view calls) for consistency across all models.
- **Context window**: 128K tokens. Extremely long prompts with many RAG examples or verbose CoT may consume context; the TokenManager limits RAG examples to 10.

## How to Cite

If you use this model in research, please cite the BI-Mam paper, the original MedGemma paper, and the datasets used.

## Contact

For questions about this model card or the BI-Mam system, refer to the project repository or the clinical validation protocol.
