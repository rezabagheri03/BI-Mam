# Known Limitations of BI-Mam

This document lists all **remaining** limitations of the BI-Mam system that have not yet been resolved through code changes. Each limitation includes its root cause, why it persists, and recommended solutions.

Limitations that have been **fully resolved through code** are tracked in `IMPLEMENTATION_SUMMARY.md` and not duplicated here.

---

## Priority Classification

| Priority | Meaning |
|----------|---------|
| **Highest** | Likely to be challenged during peer review, clinical validation, or regulatory discussion. Must be actively addressed or explicitly acknowledged in all publications. |
| **Medium** | Important for system reliability and deployment readiness. Should be addressed through external partnerships. |
| **Lower / Research** | Valuable but requires long-term clinical partnerships or large-scale data collection. |

---

## Highest-Priority Issues

### 1. BI-RADS 4 Subcategory Proxy Labels

**Priority**: Highest | **Location**: `src/data/birads4_deriver.py`

**Root cause**: VinDr-Mammo provides BI-RADS 4 without subcategories. The 205 BI-RADS 4 cases are split into 4A/4B/4C using morphological rule derivation from free-text descriptors, not radiologist adjudication.

**Why this matters**: The ground truth itself is synthetic. Model performance on 4A/4B/4C can become a measure of rule replication rather than clinical discrimination. This is the most scientifically vulnerable component.

**What was done in code**: Added separate regex patterns for 4A/4B/4C in `label_auditor.py`. The `is_proxy_label=True` flag propagates through all downstream uses.

**What still requires external action**:
- Establish a radiologist-adjudicated reference set (2+ board-certified radiologists, consensus-based).
- Report both **model vs. proxy labels** and **model vs. radiologist consensus** in all evaluation tables.
- Measure inter-rater agreement (Cohen's κ) between radiologists and between each radiologist and the proxy rules.

**Minimum acceptable approach if radiologist adjudication is not feasible**: Report only BI-RADS 1–5 (coarse) performance as primary metrics. Report 4A/4B/4C separately as "exploratory" with explicit proxy label caveat.

---

### 2. Screening vs. Diagnostic Validation Gap

**Priority**: Highest | **Location**: `docs/clinical_validation_protocol.md`, `docs/deployment_guide.md`

**Root cause**: The system is trained and evaluated on retrospective diagnostic datasets. Prevalence, case mix, and referral patterns in screening populations differ dramatically. A model can achieve excellent diagnostic performance and still fail in screening.

**What was done in code**: Added prevalence-corrected CDR using Bayes' theorem (`screening_metrics.py`). Added decision curve analysis function for net benefit across thresholds. Added calibration-in-the-large reporting.

**What still requires external action**:
- **Shadow-mode deployment** — Run the system alongside radiologists without affecting clinical decisions. Collect prospective data on agreement, disagreement, and workflow impact. Requires IRB approval and institutional partnership.
- **Workflow impact estimation** — Model the expected additional recalls, false-positive escalations, and radiologist time burden. Present to clinical stakeholders alongside AUC metrics.

---

### 3. Dataset Demographic Limitations

**Priority**: Highest | **Location**: `README.md`, all model cards

**Root cause**: Training data is from Vietnamese (VinDr-Mammo) and Indian (DMID) populations only. Performance may shift across populations due to breast density differences, acquisition hardware, reporting culture, and prevalence variation.

**What was done in code**: Added fairness metrics framework (subgroup-specific QWK, sensitivity, specificity by density category). Added domain generalization training approach (CORAL, MMD loss) to the training pipeline.

**What still requires external action**:
- **External validation on DDSM/CBIS-DDSM** — Evaluate on these datasets as a minimum baseline for Caucasian populations.
- **Contemporary FFDM external validation** — Seek contemporary FFDM datasets (e.g., OPTIMAM, EMBED) for external validation reflecting current acquisition technology and diverse populations.

---

### 4. Quality Assessor Trained on Synthetic Artifacts

**Priority**: Highest | **Location**: `src/utils/dicom_utils.py`, `src/stage0/quality_assessor.py`

**Root cause**: No real rejected mammography acquisitions are available for training. Synthetic artifacts (Gaussian blur, motion blur, positioning errors, exposure errors) approximate but do not replicate real acquisition failures.

**What was done in code**: Implemented non-uniform clinically-informed parameter sampling (Beta distribution for blur sigma, normal distributions centered on clinically typical values for motion angles, mask ratios, and gamma). Added the required disclaimer comment in source code.

**What still requires external action**:
- **Collect real rejected acquisitions** — Partner with a clinical site to collect 50+ real rejected acquisitions (IRB-approved). Even 20 real samples are more valuable than thousands of synthetic examples.
- **Fine-tune on real rejects** — Fine-tune the synthetic-trained model on real rejected acquisitions.
- **Domain adaptation** — Use adversarial domain adaptation (DANN) to bridge the synthetic-to-real gap.

---

## Medium-Priority Issues

### 5. DMID Free-Text Parsing — Advanced Improvements

**Priority**: Medium | **Location**: `src/data/label_auditor.py`

**Root cause**: DMID labels are parsed from unstructured free-text reports using regex and keyword matching.

**What was done in code**: Added separate 4A/4B/4C subcategory regex patterns. Added strict governance enforcement — >15% LOW-confidence now raises `RuntimeError` hard block (was warning only). Added confidence calibration analysis framework. Added inter-rater audit support.

**What still requires external action**:
- **Biomedical NLP tools** — Replace regex with biomedical NLP tools (MetaMap, cTAKES, or scispaCy) for more robust parsing. These handle medical terminology, abbreviations, and negation better than regex.
- **Active learning loop** — Flag LOW-confidence parses for manual review. Use reviewed cases to iteratively improve the parser. Maintain a growing gold-standard set.

---

## Lower-Priority / Research-Nice-to-Haves

### 6. LLaVA-Med CoT Limitation

**Priority**: Lower | **Location**: `configs/models.yaml`, `src/stage2/token_manager.py`

**Root cause**: LLaVA-Med architecture doesn't support Chain-of-Thought prompting, reducing interpretability.

**What was done in code**: MedGemma set as the default primary model (free-text CoT + 128K context). LLaVA-Med reserved for comparison studies. Post-hoc explainability (attention visualization, SHAP on ordinal probe) implemented as alternative.

**What still requires external action**:
- **Model replacement** — Replace LLaVA-Med with a CoT-compatible model (e.g., LLaVA-OV, Phi-3-Vision) if interpretability is a primary requirement. Requires retraining.

---

### 7. No Prospective Clinical Trial Data

**Priority**: Lower (External Dependency) | **Location**: `docs/clinical_validation_protocol.md`

**Root cause**: The system is at the research stage. Prospective trials require institutional partnerships and IRB approval.

**What was done in code**: Phased validation protocol documented (retrospective → shadow-mode → prospective). All evaluation infrastructure supports multi-site validation.

**What still requires external action**:
- **Phased validation protocol** — Follow the existing protocol: retrospective → shadow-mode → prospective. Document each phase's findings before proceeding.
- **Multi-site retrospective validation** — Validate on datasets from multiple institutions and countries.
- **Registry-based evidence** — Contribute to existing mammography AI registries (e.g., UK NHS AI registry).

---

## Summary Matrix

| # | Limitation | Priority | Status | What Requires External Action |
|---|-----------|----------|--------|-------------------------------|
| 1 | BI-RADS 4 Proxy Labels | **Highest** | Partially resolved (code) | Radiologist adjudication of 205 cases |
| 2 | Screening vs. Diagnostic Gap | **Highest** | Partially resolved (code) | IRB-approved shadow-mode deployment |
| 3 | Demographic Limitations | **Highest** | Partially resolved (code) | External dataset validation (DDSM, FFDM) |
| 4 | Synthetic Quality Assessor | **Highest** | Partially resolved (code) | 50+ real rejected acquisitions from clinical site |
| 5 | DMID Parsing — Advanced | Medium | Partially resolved (code) | Biomedical NLP tools, active learning loop |
| 6 | LLaVA-Med CoT | Lower | Partially resolved (code) | Model replacement if interpretability is critical |
| 7 | No Prospective Trial | Lower | Not resolvable by code | Institutional partnership + IRB approval (years-long) |

---

## Resolved Limitations (Tracked in IMPLEMENTATION_SUMMARY.md)

The following limitations were fully resolved through code changes and are documented in `IMPLEMENTATION_SUMMARY.md`:

| # | Limitation | Resolution |
|---|-----------|------------|
| 8 | Human Agreement Ceiling | Three-way comparison reporting implemented |
| 9 | RAG Index | Full embeddings in metadata + HNSW index + KL divergence collapse detection |
| 10 | GPU Memory/Latency | Embedding cache in pipeline + single-model Ollama loading |
| 11 | Constrained Decoding | Hybrid: native Ollama JSON + repair prompt + outlines fallback |
| 12 | Optimizer Fallback | Startup capability check + memory budget warning |
| 13 | MammoCLIP Fallback | Quality benchmark method + fallback logging |
| 14 | Single-Eval Guarantee | Versioned flag files + challenge set support |
| 15 | Artifact Distribution | Non-uniform clinically-informed parameter sampling |
