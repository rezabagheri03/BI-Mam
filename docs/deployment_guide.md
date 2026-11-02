# BI-Mam Deployment Guide

**Version:** 2.0
**Last Updated:** 2026-06-20
**Target:** Windows 11 Native + NVIDIA RTX 5070 (12GB VRAM, Blackwell)

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Requirements](#2-system-requirements)
3. [Quick Start (5 Steps)](#3-quick-start-5-steps)
4. [Detailed Setup](#4-detailed-setup)
5. [Downloading Datasets](#5-downloading-datasets)
6. [Running the Pipeline](#6-running-the-pipeline)
7. [Training Models](#7-training-models)
8. [Evaluation](#8-evaluation)
9. [API Usage](#9-api-usage)
10. [12GB VRAM Optimization](#12gb-vram-optimization)
11. [Troubleshooting](#troubleshooting)
12. [Security & PHI Protection](#security--phi-protection)

---

## 1. Overview

BI-Mam is a fully local, privacy-preserving AI pipeline for mammography report generation and BI-RADS classification. It processes DICOM mammography images and produces structured clinical reports with uncertainty quantification and safety routing.

**What makes BI-Mam different:**
- **100% local** — No external API calls, all patient data stays on your machine
- **Multi-model** — Supports MedGemma (4B), LLaVA-Med (7B), and Qwen2.5-VL (7B)
- **Safety-first** — BI-RADS 5 always triggers urgent review, conformal prediction with calibrated uncertainty
- **Research-ready** — MLflow tracking, single-evaluation guarantee, challenge set support

**Pipeline stages:**
```
DICOM Images → Quality Assessment → Multi-Resolution Analysis → RAG + VLM Report Generation → BI-RADS Classification → Conformal Prediction → Safety Routing
```

---

## 2. System Requirements

### Minimum Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | NVIDIA RTX 5070 (12GB VRAM) | RTX 4090 (24GB) or A6000 (48GB) |
| **RAM** | 32 GB | 64 GB |
| **Storage** | 500 GB SSD | 1 TB NVMe SSD |
| **CPU** | 8-core (Intel i7 / AMD Ryzen 7) | 16-core (Intel i9 / AMD Ryzen 9) |

### Software

| Software | Version | Purpose |
|----------|---------|---------|
| **Windows 11** | 22H2 or later | Operating system |
| **Python** | 3.11.x (exact) | Runtime |
| **CUDA** | 12.8+ | GPU compute |
| **PyTorch** | 2.6+ nightly | Deep learning framework |
| **Ollama** | 0.1.0+ | Local VLM serving |
| **Git** | Latest | Version control |

> **⚠️ Important:** RTX 5070 (Blackwell architecture) requires **CUDA 12.8+** and **PyTorch 2.6+ nightly**. Standard PyTorch stable releases do NOT support Blackwell GPUs.

---

## 3. Quick Start (5 Steps)

If you want to get running immediately:

```powershell
# 1. Clone and enter the project
cd E:\Projects\BI-Mam\New folder\BI-Mam

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install PyTorch (Blackwell/RTX 5070)
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# 4. Install all other dependencies
pip install -r requirements.txt

# 5. Verify everything works
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
pytest tests/ -v -m "not gpu" --tb=short
```

Expected output:
```
CUDA: True, GPU: NVIDIA GeForce RTX 5070
=================== test session starts ===================
...
```

---

## 4. Detailed Setup

### Step 1: Install Prerequisites

**1.1 Python 3.11.x**
- Download from [python.org/downloads/release/python-3119](https://www.python.org/downloads/release/python-3119/)
- During installation, check:
  - ✅ **Add Python to PATH**
  - ✅ **Disable path length limit**

**1.2 Git for Windows**
- Download from [git-scm.com/download/win](https://git-scm.com/download/win)
- Use default settings during installation

**1.3 CUDA 12.8 Toolkit**
- Download from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads?target_os=Windows&target_arch=x86_64)
- Choose: Windows 11 → exe (local) → Install with **Express** settings
- Verify: `nvcc --version` should show CUDA 12.8+

**1.4 Visual C++ Build Tools**
- Download from [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
- Install **"Desktop development with C++"** workload
- This is required for compiling FAISS, bitsandbytes, and other packages

**1.5 Ollama for Windows**
- Download from [ollama.com/download/windows](https://ollama.com/download/windows)
- Install and verify: `ollama --version`

### Step 2: Create Python Environment

```powershell
# Navigate to project directory
cd E:\Projects\BI-Mam\New folder\BI-Mam

# Create virtual environment
python -m venv .venv

# Activate it (PowerShell)
.venv\Scripts\Activate.ps1

# If you get an execution policy error, run:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Upgrade pip
python -m pip install --upgrade pip setuptools wheel
```

### Step 3: Install PyTorch for RTX 5070 (Blackwell)

```powershell
# Install PyTorch nightly with CUDA 12.8 support
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Verify CUDA is available
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
```

**Expected output:**
```
CUDA: True, GPU: NVIDIA GeForce RTX 5070
```

> **Note:** If PyTorch stable has added Blackwell support by the time you read this, you can use the stable version instead:
> `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`

### Step 4: Install All Dependencies

```powershell
pip install -r requirements.txt
```

**If `faiss-gpu` fails** (common on Windows), use the CPU version:
```powershell
pip uninstall faiss-gpu -y
pip install faiss-cpu
```

> **Why CPU FAISS?** For 12GB VRAM, CPU-based FAISS is actually recommended — it frees GPU memory for model inference. The embedding computation is fast on modern CPUs.

**If `bitsandbytes` fails to compile:**
```powershell
# Try the precompiled Windows wheel
pip install bitsandbytes-windows
```

### Step 5: Configure Environment

```powershell
# Copy the example environment file
copy .env.example .env
```

Edit `.env` with your settings. The defaults work for most setups:

```env
# Paths
DATA_DIR=./data
CONFIGS_DIR=./configs
MODEL_CHECKPOINT_DIR=./src/stage3/checkpoints

# Ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL_TAG_MEDGEMMA=medgemma:4b
OLLAMA_MODEL_TAG_LLAVA_MED=llava-med:7b
OLLAMA_MODEL_TAG_QWEN=qwen2.5-vl:7b

# MLflow
MLFLOW_TRACKING_URI=sqlite:///mlflow/mlflow.db
MLFLOW_ARTIFACT_ROOT=./mlflow/artifacts

# HuggingFace Cache
HF_HOME=./cache/huggingface
TRANSFORMERS_CACHE=./cache/transformers

# Model
DEFAULT_MODEL=medgemma_4b
DEFAULT_MIL_OPTION=A

# GPU
CUDA_VISIBLE_DEVICES=0
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Conformal Prediction
CONFORMAL_ALPHA=0.10
CONFORMAL_COVERAGE_TARGET=0.90

# API
API_HOST=0.0.0.0
API_PORT=8000
API_ADMIN_TOKEN=change-me-in-production
```

### Step 6: Setup Ollama & Download Models

```powershell
# Start Ollama service (keep this window open)
ollama serve
```

In a **new PowerShell window** (with `.venv` activated):
```powershell
python scripts/setup_ollama.py
```

This script will:
1. Pull `medgemma:4b` (~4GB)
2. Pull `qwen2.5-vl:7b` (~7GB)
3. Attempt `llava-med:7b` (may require custom Modelfile)
4. Verify each model responds
5. Log versions to `configs/ollama_model_versions.txt`

> **12GB VRAM note:** You can only run **one 7B model at a time** in Ollama. The pipeline handles model switching automatically.

---

## 5. Downloading Datasets

BI-Mam works with two datasets:

| Dataset | Access | Size | Description |
|---------|--------|------|-------------|
| **DMID** | Open access (Figshare) | ~2 GB | Delhi Mammography Image Dataset |
| **VinDr-Mammo** | PhysioNet (credentialed) | ~30 GB | Vietnamese mammography dataset |

### DMID (Open Access)

```powershell
python scripts/download_datasets.py --dataset dmid
python scripts/preprocess_data.py --dataset dmid
```

### VinDr-Mammo (Requires Credentials)

1. Register at [physionet.org](https://physionet.org/)
2. Complete CITI training
3. Download the dataset
4. Place DICOM files in `data/raw/vindr_mammo/`
5. Run:
```powershell
python scripts/preprocess_data.py --dataset vindr_mammo
```

### Demo Mode (No Data Required)

The system works in **demo mode** with synthetic DICOM data for testing:
```powershell
python -c "from tests.fixtures.sample_dicom.generate import create_test_dicom; create_test_dicom('test.dcm')"
```

---

## 6. Running the Pipeline

### Build RAG Index

```powershell
# Build from training data (CPU embedding recommended for 12GB VRAM)
$env:EMBEDDING_DEVICE="cpu"
python scripts/build_rag_index.py --dataset dmid
```

### Start the API

```powershell
# Terminal 1: Start MLflow (optional, for experiment tracking)
mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --default-artifact-root ./mlflow/artifacts --host 0.0.0.0 --port 5000

# Terminal 2: Start the BI-Mam API
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

### Test the API

```powershell
# Health check
curl http://localhost:8000/health

# List available models
curl http://localhost:8000/models

# Process a DICOM file
curl -X POST "http://localhost:8000/process" `
  -F "dicom_file=@tests/fixtures/sample_dicom/test_cc_right.dcm" `
  -F "model_name=medgemma_4b"
```

### Run Tests

```powershell
# All tests (skip GPU-heavy ones on 12GB)
pytest tests/ -v -m "not gpu" --tb=short

# Specific test file
pytest tests/test_pipeline_integration.py -v --tb=short

# Clinical safety tests
pytest tests/test_clinical_safety.py -v --tb=short
```

---

## 7. Training Models

Training is only needed if you want to fine-tune the models on your own data. Pre-trained models from HuggingFace work out of the box for inference.

### Train All Models

```powershell
# Train all 3 models × 3 seeds sequentially (12GB VRAM safe)
python scripts/train_all_models.py --dataset dmid
```

This will train:
- MedGemma 4B: ~3-4 hours per seed
- LLaVA-Med 7B: ~6-8 hours per seed
- Qwen2.5-VL 7B: ~6-8 hours per seed

**Total estimated time:** 45-60 hours for all models × 3 seeds on RTX 5070.

### Train a Single Model

```powershell
python -m src.stage3.training --model medgemma_4b --seed 42 --dataset dmid
```

### Training Checkpoints

- Auto-saved to `src/stage3/checkpoints/`
- If interrupted, resume by setting `RESUME_FROM_CHECKPOINT=1` in `.env`
- Best checkpoint (by validation macro F1) is automatically selected

---

## 8. Evaluation

### Calibrate Conformal Predictor

```powershell
python scripts/calibrate_conformal.py --dataset dmid
```

This calibrates the uncertainty quantification on the validation set.

### Run Evaluation

```powershell
# Full evaluation (single-evaluation guarantee enforced)
python scripts/evaluate_all.py --dataset dmid

# Challenge set evaluation (for iterative development)
python -c "from src.evaluation import EvaluationProtocol; ep = EvaluationProtocol(); ep.run_challenge_evaluation('medgemma_4b', 'dmid')"
```

### Re-evaluation (After Bug Fixes)

```powershell
# If you fix a bug and need to re-evaluate:
python -c "
from src.evaluation import EvaluationProtocol
ep = EvaluationProtocol()
ep.run_evaluation('medgemma_4b', 'dmid', allow_re_evaluate=True, changelog='Fixed VLM prompt template')
"
```

### Generate Radiologist Evaluation Batch

```powershell
python scripts/run_radiologist_eval.py --dataset dmid
```

---

## 9. API Usage

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/models` | GET | List available models |
| `/process` | POST | Process DICOM images and return report |
| `/calibrate` | POST | Calibrate conformal predictor |

### Example: Process a Study

```powershell
curl -X POST "http://localhost:8000/process" `
  -F "dicom_file=@path/to/mammogram.dcm" `
  -F "model_name=medgemma_4b" `
  -F "patient_id=TEST001"
```

### Example Response

```json
{
  "study_metadata": {
    "patient_id": "TEST001",
    "study_date": "2024-01-15",
    "available_views": ["right_cc", "right_mlo", "left_cc", "left_mlo"]
  },
  "completeness_assessment": {
    "birads_0a": false,
    "birads_0b": false,
    "birads_0c": false,
    "proceed": true
  },
  "findings": {
    "narrative": "No suspicious masses, calcifications, or architectural distortions identified.",
    "density": "B"
  },
  "assessment": {
    "birads": "2",
    "suspicion": "healthy"
  },
  "uncertainty": {
    "prediction_set": ["2"],
    "routing_decision": "auto_proceed",
    "class_probabilities": {"0": 0.01, "1": 0.02, "2": 0.85, "3": 0.08, "4": 0.02, "5": 0.01}
  },
  "consistency_check": {
    "internal_consistency": true
  }
}
```

### Routing Decisions

| Decision | Meaning |
|----------|---------|
| `auto_proceed` | Single benign class (BI-RADS 1 or 2) — no human review needed |
| `radiologist_review_recommended` | 2 or fewer classes in prediction set — recommended review |
| `radiologist_review_required` | More than 2 classes — human review required |
| `urgent_human_review` | BI-RADS 4C or 5 detected — immediate review |

---

## 10. 12GB VRAM Optimization

The RTX 5070 has 12GB VRAM, which is below the 16GB minimum specified in the paper. The following optimizations are **already enabled** in the code:

### What's Already Configured

| Optimization | Where | Effect |
|-------------|-------|--------|
| Gradient checkpointing | `configs/training.yaml` | Reduces training memory by ~40% |
| Sequential model loading | `src/pipeline.py` | Only one model in GPU at a time |
| 4-bit quantization (QLoRA) | `configs/training.yaml` | Reduces model memory by ~75% |
| CPU FAISS | `requirements.txt` | Embeddings computed on CPU, not GPU |
| Batch size 1 | `configs/training.yaml` | Minimal memory per step |
| Mixed precision (bf16) | `configs/training.yaml` | Half the memory of fp32 |
| Embedding cache | `src/pipeline.py` | Avoids redundant embedding computation |

### Memory Management Tips

```powershell
# If you get OOM during Ollama inference, stop unused models:
ollama stop medgemma:4b
ollama stop qwen2.5-vl:7b

# Clear PyTorch cache between runs:
python -c "import torch; torch.cuda.empty_cache()"

# Monitor GPU memory:
nvidia-smi -l 1
```

### Training 7B Models on 12GB

Training 7B models on 12GB VRAM is possible but tight. If you get OOM:
1. Close all other applications
2. Set `cpu_offload_optimizer: true` in `configs/training.yaml`
3. Reduce `gradient_accumulation_steps` to 4
4. Consider training only MedGemma 4B first

---

## 11. Troubleshooting

### "CUDA not available" after PyTorch install

```powershell
# Verify CUDA toolkit
nvcc --version

# Reinstall PyTorch
pip uninstall torch torchvision torchaudio -y
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Verify
python -c "import torch; print(torch.cuda.is_available())"
```

### "Ollama connection refused"

```powershell
# Start Ollama service
ollama serve

# Or launch Ollama from Start Menu
# Verify
curl http://localhost:11434/
```

### "bitsandbytes compilation failed"

```powershell
# Option 1: Precompiled wheel
pip install bitsandbytes-windows

# Option 2: Upgrade
pip install --upgrade bitsandbytes

# Option 3: The code has a graceful fallback to torch.optim.AdamW
# Training will still work, just uses more memory
```

### "FAISS import error"

```powershell
# Use CPU version (recommended for 12GB VRAM)
pip uninstall faiss-gpu -y
pip install faiss-cpu
```

### "ModuleNotFoundError: No module named 'src'"

```powershell
# Add src to PYTHONPATH
$env:PYTHONPATH = "$env:PYTHONPATH;E:\Projects\BI-Mam\New folder\BI-Mam\src"

# Or install in editable mode
pip install -e .
```

### "CUDA out of memory" during inference

```powershell
# Stop unused Ollama models
ollama stop medgemma:4b

# Clear PyTorch cache
python -c "import torch; torch.cuda.empty_cache()"

# Reduce Ollama GPU layers
# Edit Ollama model config or use smaller model
```

### "Test fixtures not found"

```powershell
# Generate sample DICOM files
python tests/fixtures/sample_dicom/generate.py
```

---

## 12. Security & PHI Protection

BI-Mam is designed with patient privacy as a core principle:

- **100% local processing** — No data leaves your machine
- **No external API calls** — All models run locally via Ollama and HuggingFace
- **Automatic temp file cleanup** — DICOM temp files deleted immediately after processing (even on crash)
- **No patient identifiers in logs** — The API does not log patient IDs
- **Change the admin token** — Set `API_ADMIN_TOKEN` in `.env` before any deployment

### Before Deployment

1. Change `API_ADMIN_TOKEN=change-me-in-production` to a secure random string
2. Ensure your network firewall blocks external access to ports 8000 and 5000
3. Enable HTTPS if exposing the API to a network
4. Regularly audit `data/temp/` for any residual files

---

## Next Steps

1. ✅ Verify `curl http://localhost:8000/health` returns `{"status": "healthy"}`
2. ✅ Download DMID dataset (open access) to test the full pipeline
3. ✅ Register for [PhysioNet](https://physionet.org/) to access VinDr-Mammo
4. ✅ Run training when ready: `python scripts/train_all_models.py`
5. ✅ Run evaluation: `python scripts/evaluate_all.py`
6. ✅ Review model cards in `docs/model_cards/`

For detailed limitation analysis, see `KNOWN_LIMITATIONS.md`.
For implementation details, see `IMPLEMENTATION_SUMMARY.md`.
