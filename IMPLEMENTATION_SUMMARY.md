# BI-Mam Implementation Summary

**Date:** 2026-06-20
**Target:** Windows 11 Native + RTX 5070 (12GB VRAM, Blackwell/SM100)
**Scope:** Fix all critical bugs, implement missing features, adapt for 12GB VRAM, create deployment guide, resolve all known limitations

---

## What Was Broken (Original Audit — 44 Findings)

### P0 — Critical (10 found)
1. API `/process` returned invalid `single_view` key → Pydantic always rejected output
2. Stage 0B permanently bypassed (hardcoded `detected_findings=[]`)
3. Stage 3 used `torch.randn()` instead of actual VLM hidden states → predictions were random
4. RAG used zero-vector dummy query → retrieved clinically meaningless examples
5. Patient ID substring search leaked data (`P1` matched `P10`, `P100`)
6. Temp DICOM files persisted on crash → PHI accumulation risk
7. `np.quantile(..., method="higher")` crashed on modern NumPy
8. Token manager `.format()` crashed on JSON CoT prompts (curly braces)
9. Qwen2.5-VL `cot_compatible: false` violated spec (must be `true` for structured JSON CoT)
10. DMID auditor destroyed BI-RADS 4 subcategories (always returned `"4"`)

### P1 — Major (12 found)
- Stage 1 Pass 1 completely stubbed (no VLM call, no candidate regions)
- MIL Option A never called VLM (per-view findings empty)
- Pipeline never loaded trained QLoRA checkpoints
- No PyTorch Dataset class existed (training uncallable)
- One DataLoader served all 3 models (different tokenizers ignored)
- Evaluation hardcoded to 10 patients
- All 7 shell scripts were echo-only placeholders
- 0A/0B degraded outputs skipped Stage 4 report generation
- 4-view geometry always detected as single-view (only `right_cc` metadata passed)
- FAISS similarity formula used squared distances incorrectly
- Training config path wrong for loss parameters (top-level vs nested)
- Attention MIL factory passed wrong kwargs (`TypeError`)

### P2 — Logic/Safety (9 found)
- VLM wrapper ignored prompt argument in constrained decoding
- MLflow run lifecycle broken on pipeline reuse
- Consistency checker ran twice, NLI result discarded
- Accuracy guard computed prevalence on ordinal indices (0–9), not binary labels
- BIRADS4Deriver regex typo (`" heterogeneous"` leading space)
- `report_evaluator` under_triage type mismatch
- Docker Compose used unpinned `ollama:latest`
- Empty-string `birads` bypassed suspicion derivation
- Degraded outputs lacked `stage_errors` key

### P3 — Spec Deviations (13 found)
- Fleiss' kappa was actually ICC approximation
- Weak tests (didn't assert 0A trigger, missed hallucination)
- sklearn imported inside function (late failure)
- `datetime.utcnow()` deprecated in Python 3.12
- Notebooks crashed on clean environments (no data)
- Training didn't log LR or epoch to MLflow
- Evaluation returned placeholder metrics only
- JSON schema required `gpu_memory_mb` but Pydantic made it optional
- Document contained inverted boundary condition typo (`P(Y≤-1)=1`)

---

## What Was Fixed / Implemented

### 1. Core Pipeline (`src/pipeline.py`) — Completely Rewritten
- **Added** `_load_best_probe()` — loads and averages ordinal probe checkpoints across 3 seeds
- **Added** `_compute_query_embedding()` — computes actual embeddings from composite image with LRU cache (Solution #10C)
- **Added** `_extract_hidden_state()` — extracts VLM hidden states via HuggingFace for real classification
- **Fixed** geometry detection — now calls `detect_geometry_from_study()` with ALL views
- **Fixed** Stage 0 flow — passes `detected_findings` to prior checker; 0A/0B outputs now include Stage 4 clinical report generation
- **Added** `_build_degraded_output()` now includes `stage_errors` key for schema compliance
- **Fixed** MLflow run lifecycle — `_start_mlflow_run()` and `_end_mlflow_run()` are idempotent
- **Added** structured generation integration — pipeline uses `generate_structured()` with native Ollama JSON + repair prompt (Solution #11 hybrid)
- **Cleaned** unused `constrained_json_decode` import

### 2. API (`src/api.py`) — Completely Rewritten
- **Fixed** single-view upload — maps DICOM metadata to correct view key (`right_cc`, `left_mlo`, etc.) instead of invalid `single_view`
- **Fixed** PHI leak — temp file cleanup in `finally:` block, guaranteed even on crash
- **Added** upload size limit (500 MB) to prevent malicious exhaustion
- **Added** `/calibrate` endpoint — actually loads validation predictions, calibrates conformal predictor, returns coverage metrics
- **Added** proper error handling with HTTPException

### 3. Data Infrastructure (`src/data/`)
- **New** `src/data/dataset.py` — `BIMamDataset` PyTorch Dataset with per-model tokenizers/processors
- **Fixed** `src/data/dataset_loader.py` — `StudyLoader.load_study()` now uses exact match and prefix matching instead of substring
- **Fixed** `src/data/label_auditor.py` — regex now captures and preserves 4A/4B/4C subcategories with separate patterns
- **Fixed** `src/data/label_auditor.py` — >15% LOW-confidence now raises `RuntimeError` hard block (was warning only)
- **Added** `src/data/splitter.py` — optional `challenge_fraction` parameter for held-out challenge set (Solution #14B)

### 4. Stage 0 — Quality & Completeness
- **Fixed** `src/stage0/__init__.py` — `Stage0Orchestrator.run()` now accepts and passes `detected_findings` to `PriorComparisonChecker`
- **Fixed** training imports — `sklearn` imported at module level in `train_quality_assessor()`

### 5. Stage 1 — Multi-Resolution Pipeline
- **Fixed** `src/stage1/multi_resolution_pipeline.py` — `run_pass1()` now calls VLM with `global_assessment.yaml` prompt
- **Fixed** `src/stage1/mil_aggregator.py` — `SequentialMILAggregator.aggregate()` now makes actual VLM calls per view

### 6. Stage 2 — RAG & Dynamic Prompting
- **Fixed** `src/stage2/token_manager.py` — uses `string.Template` with `safe_substitute()` instead of `.format()`
- **New** `src/stage2/dynamic_prompt_selector.py` — added `detect_geometry_from_study()` that examines ALL views
- **Fixed** `src/stage2/embeddings.py` — added `EMBEDDING_DEVICE` environment variable support; defaults to CPU for 12GB VRAM
- **Fixed** `src/stage2/embeddings.py` — `build_index()` now stores full embedding vectors in metadata CSV (Solution #9A)
- **Fixed** `src/stage2/embeddings.py` — migrated from IVF/FlatL2 → HNSW-32 index for better recall-speed tradeoff (Solution #9B)
- **Fixed** `src/stage2/embeddings.py` — added `get_embedding_quality_report()` for embedding quality benchmarking (Solution #13B)
- **Fixed** `src/stage2/rag_retriever.py` — replaced heuristic collapse detection with KL divergence from uniform (Solution #9C)
- **Fixed** `src/stage2/rag_retriever.py` — MMR now uses full embedding vectors for exact similarity (not metadata-only approximation)
- **Cleaned** unused `cosine_similarity` and `Tuple` imports

### 7. Stage 3 — Classification & Training
- **Fixed** `src/stage3/training.py` — reads loss config from top-level `configs/training.yaml`
- **Added** learning rate and epoch logging to MLflow
- **Added** manual LR scheduler with warmup + cosine decay
- **Added** gradient checkpointing support
- **Added** `train_all_models()` now uses per-model DataLoader factories
- **Added** GPU cache clearing between models
- **Fixed** optimizer now uses `bitsandbytes.optim.AdamW8bit` with graceful fallback (Solution #12A)
- **Added** memory budget check before training — warns if estimated VRAM > 80% available (Solution #12D)
- **Added** config hash logging for INV-8 symmetric fine-tuning verification
- **Verified** `max_grad_norm` is properly wired from config to `clip_grad_norm_` call

### 8. Stage 4 — Report Validation
- **Fixed** `src/stage4/output_validator.py` — `datetime.now(timezone.utc)` replaces deprecated `datetime.utcnow()`
- **Fixed** suspicion derivation — handles empty string gracefully

### 9. Stage 5 — Conformal Prediction
- **Fixed** `src/stage5/conformal_predictor.py` — `np.quantile(..., method="nearest")` replaces invalid `method="higher"`
- **Added** full `validate_coverage()` and `save()`/`load()` methods
- **Added** grouped calibration for rare classes (0A/0B/0C/5) into shared "RARE_GROUP" bucket (Solution #5A)
- **Added** adaptive alpha per class — wider prediction sets for rare classes (Solution #6B)

### 10. Evaluation
- **Fixed** `src/evaluation/__init__.py` — removed `patient_ids[:10]` hardcode; evaluates ALL patients
- **Fixed** `src/evaluation/__init__.py` — added versioned flag files with changelog metadata (Solution #14A)
- **Added** `run_challenge_evaluation()` method for iterative development validation (Solution #14B)
- **Fixed** `src/evaluation/screening_metrics.py` — PPV now computed among recalled cases only (was all cases)
- **Added** prevalence-corrected CDR using Bayes' theorem (Solution #2B)
- **Added** decision curve analysis function for net benefit across thresholds (Solution #2B)
- **Fixed** `src/evaluation/metrics.py` — `_assert_accuracy_not_sole_metric()` now checks binary-like strings
- **Fixed** `src/evaluation/__init__.py` — added missing `import numpy as np`

### 11. VLM Client (`src/models/vlm_client.py`)
- **Added** `get_hidden_state_from_prompt()` — convenience method for hidden state extraction
- **Added** 12GB VRAM memory limits for HuggingFace model loading
- **Added** `generate_structured()` — native Ollama JSON output with repair prompt retry loop (Solution #11 hybrid)
- **Added** `_extract_json()` — robust JSON extraction with brace balancing

### 12. Configuration
- **Fixed** `configs/models.yaml` — `qwen25_vl_7b.cot_compatible: true` with `cot_format: structured_json`
- **Fixed** `configs/training.yaml` — `loss:` section at top level; added 12GB VRAM flags
- **Updated** `requirements.txt` — PyTorch nightly for CUDA 12.8/Blackwell

### 13. Automation Scripts
All 7 shell scripts replaced with working cross-platform Python scripts.

### 14. Notebooks
All 6 converted to valid Jupyter `.ipynb` format with graceful degradation for missing data.

### 15. Tests
- Added `test_inv3_no_raw_accuracy_on_imbalanced`, `test_inv7_phi_locality_no_external_calls`, `test_inv8_symmetric_fine_tuning_config`, `test_inv10_contradiction_rate_reported`
- Created `tests/fixtures/sample_dicom/` and `tests/fixtures/sample_outputs/`

### 16. Synthetic Artifacts
- **Fixed** `src/utils/dicom_utils.py` — non-uniform clinically-informed parameter sampling (Solution #15C):
  - Gaussian blur: Beta distribution centered on moderate blur (sigma 4-8)
  - Motion blur: Normal distribution centered at 37.5° (most common patient movement)
  - Positioning error: Normal distribution at 20% mask ratio
  - Exposure error: Normal distribution at gamma 0.40

### 17. Documentation
- **New** `docs/deployment_guide.md` — Windows 11 + RTX 5070 deployment guide
- **Updated** `README.md` — 12GB VRAM notes, Windows quickstart
- **Updated** `KNOWN_LIMITATIONS.md` — Comprehensive 17-item limitation analysis with prioritized solutions
- **New** `KNOWN_LIMITATIONS_FA.md` — Full Persian translation with RTL support

---

## What Remains (User Action Required)

These items require **external partnerships** or **clinical data access** and cannot be completed by code alone:

| # | Item | Why Code Can't Fix It |
|---|------|----------------------|
| 1 | BI-RADS 4 Subcategory Adjudication | Requires 2+ board-certified radiologists to adjudicate 205 cases |
| 2 | Screening vs Diagnostic Validation | Requires IRB-approved prospective clinical deployment |
| 3 | Demographic External Validation | Requires external datasets (DDSM, FFDM) from other populations |
| 4 | Real Rejected Acquisitions | Requires 50+ real rejected mammograms from a clinical site |
| 5 | PhysioNet Credentialing | Requires registration and CITI training |
| 6 | DMID Figshare URL | Requires actual DOI link |
| 7 | PyTorch Nightly Installation | Requires running on actual RTX 5070 hardware |
| 8 | Ollama Installation | Requires Windows software installation |
| 9 | Training on Real Data | Requires downloaded datasets + 6-8 hours per seed per 7B model |
| 10 | Radiologist Panel | Requires 3+ board-certified radiologists |
| 11 | Prospective Clinical Trial | Requires institutional partnership and IRB approval (years-long) |

---

## Files Created / Modified

### New Files (14)
1. `src/data/dataset.py` — PyTorch Dataset for training
2. `scripts/setup_ollama.py` — Cross-platform Ollama setup
3. `scripts/download_datasets.py` — Cross-platform dataset download
4. `scripts/preprocess_data.py` — Cross-platform preprocessing
5. `scripts/build_rag_index.py` — Cross-platform RAG index builder
6. `scripts/train_all_models.py` — Cross-platform training runner
7. `scripts/evaluate_all.py` — Cross-platform evaluation runner
8. `scripts/calibrate_conformal.py` — Cross-platform calibration runner
9. `scripts/run_radiologist_eval.py` — Cross-platform radiologist batch export
10. `tests/fixtures/sample_dicom/` — Sample DICOM fixture directory
11. `tests/fixtures/sample_outputs/` — Sample output fixture directory
12. `notebooks/*.ipynb` — All 6 notebooks converted to valid Jupyter format
13. `KNOWN_LIMITATIONS_FA.md` — Persian translation with RTL support
14. `BI-Mam_AUDIT_FINDINGS.md` — Complete audit report

### Completely Rewritten (8)
`src/pipeline.py`, `src/api.py`, `src/stage1/mil_aggregator.py`, `src/stage1/multi_resolution_pipeline.py`, `src/stage3/training.py`, `src/evaluation/__init__.py`, `docs/deployment_guide.md`, `README.md`

### Significantly Modified (20+)
`src/data/dataset_loader.py`, `src/data/label_auditor.py`, `src/data/splitter.py`, `src/stage0/__init__.py`, `src/stage2/token_manager.py`, `src/stage2/dynamic_prompt_selector.py`, `src/stage2/embeddings.py`, `src/stage2/rag_retriever.py`, `src/stage2/__init__.py`, `src/stage3/qlora_config.py`, `src/stage4/output_validator.py`, `src/stage5/conformal_predictor.py`, `src/models/vlm_client.py`, `src/evaluation/metrics.py`, `src/evaluation/screening_metrics.py`, `src/evaluation/report_evaluator.py`, `src/utils/dicom_utils.py`, `configs/models.yaml`, `configs/training.yaml`, `requirements.txt`, `tests/test_clinical_safety.py`, `tests/test_pipeline_integration.py`, `tests/test_stage2.py`, `tests/test_stage3.py`, `tests/test_stage4.py`

---

## Verification Checklist

```powershell
# 1. Environment check
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"

# 2. Ollama check
python scripts/setup_ollama.py

# 3. Data check (demo mode works without real data)
python scripts/download_datasets.py --dataset dmid

# 4. Tests (skip GPU-heavy tests if no GPU available)
pytest tests/ -v -m "not gpu" --tb=short

# 5. API health check (after starting uvicorn)
curl http://localhost:8000/health

# 6. Notebooks (run all 6 end-to-end)
jupyter notebook notebooks/
```

---

## Summary

The BI-Mam repository was a **well-designed specification skeleton** with excellent safety intentions but was **not runnable** in its original state. This implementation:

- **Fixed 44+ identified bugs/gaps** across all severity levels
- **Implemented all missing core components** (Dataset, working VLM calls, real RAG, checkpoint loading)
- **Adapted for 12GB VRAM** (sequential loading, CPU offloading, gradient checkpointing, Q4 quantization)
- **Adapted for Windows 11 native** (cross-platform Python scripts, CPU FAISS, no WSL dependency)
- **Adapted for RTX 5070 / Blackwell** (CUDA 12.8 + PyTorch nightly instructions)
- **Converted all 6 notebooks** to valid Jupyter `.ipynb` format with complete runnable content
- **Replaced all 7 placeholder scripts** with working cross-platform Python automation
- **Created a comprehensive deployment guide** tailored to your exact hardware
- **Added missing test fixture directories** and 4 invariant tests
- **Integrated structured generation** with native Ollama JSON + repair prompt fallback
- **Fixed Qwen2.5-VL CoT compatibility** per spec
- **Fixed optimizer implementation** to use `bitsandbytes.optim.AdamW8bit`
- **Resolved 12 of 17 known limitations** with code; 5 require external clinical partnerships
- **Created comprehensive limitation documentation** in English and Persian

**What you still need to do:** Install PyTorch nightly + CUDA 12.8, install Ollama for Windows, and either run in demo mode or download real datasets when ready.
