# BI-Mam: Multi-Model AI Pipeline for Mammography Report Generation

**Classification:** Implementation Specification | **Version:** 1.0

BI-Mam is a locally-deployed, privacy-preserving, multi-model AI pipeline for mammography report generation and BI-RADS classification. The system processes DICOM mammography images and produces structured clinical reports with uncertainty quantification and safety routing.

---

## System Overview

- **Target hardware:** Consumer-grade GPU workstation (minimum: **12GB VRAM** for 4B models, **16GB recommended** for 7B models, 32GB RAM, 500GB SSD)
- **Deployment:** Entirely on-premises with no external API calls
- **Primary models:** MedGemma (4B), LLaVA-Med (7B), Qwen2.5-VL (7B)
- **Primary datasets:** VinDr-Mammo (PhysioNet, credentialed) and DMID (Figshare, open access)
- **Output:** Validated JSON report conforming to the complete BI-RADS schema {0A, 0B, 0C, 1, 2, 3, 4A, 4B, 4C, 5}

---

## Quickstart (Windows 11 / Native)

```powershell
# 1. Clone and enter repository
cd C:\Projects\bimam

# 2. Create virtual environment (Python 3.11+; tested on 3.14)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install PyTorch with CUDA 12.8 wheels (required for RTX 5070 / Blackwell)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 4. Install all dependencies
pip install -r requirements.txt

# 5. Copy environment template
copy .env.example .env
# Edit .env with your settings (API_ADMIN_TOKEN, etc.)

# 6. Setup Ollama and pull models
python scripts\setup_ollama.py

# 7. Download datasets (DMID is open access; VinDr-Mammo requires PhysioNet credentials)
python scripts\download_datasets.py --dataset dmid

# 8. Preprocess data
python scripts\preprocess_data.py --dataset dmid

# 9. Build RAG index (CPU recommended for 12GB VRAM)
set EMBEDDING_DEVICE=cpu
python scripts\build_rag_index.py --dataset dmid

# 10. Run tests
pytest tests\ -v --tb=short

# 11. Start MLflow UI (optional, for tracking)
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000

# 12. Start the API and open the workspace
uvicorn src.api:app --host 0.0.0.0 --port 8000
# then visit http://localhost:8000
```

## Web workspace

The API serves a local, single-page workspace at `http://localhost:8000/` (no extra
dependencies, no build step):

- **New study** — drop 1–4 DICOM files. Each file is previewed and its view
  (`right_cc`, `left_cc`, `right_mlo`, `left_mlo`) detected from metadata; override it
  from the slot dropdown if needed. Runs the whole study once and renders one report:
  BI-RADS, suspicion, routing, prediction set with per-class probabilities, quality,
  completeness (0A/0B/0C), narrative and structured findings, consistency, explainability
  and provenance. Reports can be downloaded as JSON.
- **History** — reports are saved to `data/reports/` and listed here (search by patient
  or BI-RADS, reopen, delete).
- **Admin** — shows which offline artifacts exist (splits, RAG index, calibration,
  checkpoints, MLflow db) and runs conformal calibration with `API_ADMIN_TOKEN`.
- **Bilingual EN/FA** toggle with RTL layout; the choice is remembered in the browser.

The UI is plain HTML/CSS/JS in `web/` and talks only to the same-origin API, so no
patient data leaves the machine. API endpoints behind it: `/process-study`, `/preview`,
`/history`, `/admin/artifacts`, plus the existing `/process`, `/health`, `/models`,
`/calibrate`.

![BI-Mam study report and intake frames](docs/screenshots/study-en.png)

Persian interface: [docs/screenshots/study-fa.png](docs/screenshots/study-fa.png) ·
mobile: [docs/screenshots/study-mobile.png](docs/screenshots/study-mobile.png)

## Quickstart (Linux / Docker)

```bash
# 1. Clone and enter repository
cd bimam

# 2. Copy environment template
cp .env.example .env

# 3. Build and start services (requires WSL2 on Windows for GPU support)
docker compose up -d

# 4. Install Python dependencies (if not using Docker for dev)
pip install -r requirements.txt

# 5. Setup Ollama and pull models
python scripts/setup_ollama.py

# 6. Download datasets
python scripts/download_datasets.py --dataset dmid

# 7. Preprocess
python scripts/preprocess_data.py --dataset dmid

# 8. Build RAG index
EMBEDDING_DEVICE=cpu python scripts/build_rag_index.py --dataset dmid

# 9. Run tests
pytest tests/ -v --tb=short

# 10. Start MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000
```

---

## Repository Structure

```
bimam/
├── README.md
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── .env.example
├── mlflow/                    # MLflow tracking database
├── configs/                   # Model, training, prompt, and schema configs
├── data/                      # Raw, processed, splits, embeddings, audits
├── src/                       # All source modules (stages 0-5, data, models, evaluation)
├── web/                       # Local web workspace (HTML/CSS/JS, no build step)
├── scripts/                   # Cross-platform Python automation scripts
├── notebooks/                 # Jupyter analysis notebooks (with graceful degradation)
├── tests/                     # Unit and integration tests
└── docs/                      # Guides, protocols, model cards, deployment guide
```

---

## Phases

| Phase | Description | Key Deliverable |
|-------|-------------|---------------|
| 0 | Environment & Infrastructure | Docker, Ollama, MLflow, GPU ready |
| 1 | Data Infrastructure | DICOM loaders, splits, label auditing |
| 2 | Stage 0 — Quality & Completeness | Image quality, prior check, view reasoner |
| 3 | Stage 1 — Multi-Resolution DICOM | Global + patch pipeline, MIL aggregation |
| 4 | Stage 2 — RAG & Dynamic Prompting | MammoCLIP embeddings, MMR retrieval, prompts |
| 5 | Stage 3 — Classification | Ordinal probe, QLoRA fine-tuning, hybrid loss |
| 6 | Stage 4 — Report Generation | MedNLI consistency, Pydantic validation, metrics |
| 7 | Stage 5 — Uncertainty & Routing | Conformal prediction, safety routing |
| 8 | Full Pipeline Integration | End-to-end orchestration |
| 9 | Evaluation Framework | Metrics, screening metrics, radiologist protocol |
| 10 | Safety Testing & Clinical Validation | Safety suite, known limitations |
| 11 | Deployment Infrastructure | REST API, model cards, deployment guide |
| 12 | Notebooks & Final Validation | 6 notebooks, formatting, coverage |

---

## Hardware Requirements

- **Minimum:** NVIDIA GPU with **12GB VRAM** (e.g., RTX 5070), 32GB RAM, 500GB SSD
- **Recommended:** NVIDIA GPU with **16GB+ VRAM** (e.g., RTX 4080, RTX 4090, A4000, A5000), 64GB RAM, 1TB NVMe SSD
- **CUDA:** 12.8 or later for RTX 5070 (Blackwell). Earlier GPUs use CUDA 12.1+
- **OS:** Windows 11, Linux (Ubuntu 22.04 recommended), or macOS with Apple Silicon (CPU-only)

### 12GB VRAM Optimizations

The system is adapted for 12GB VRAM cards (e.g., RTX 5070):
- **Sequential model training**: One model at a time, GPU cache cleared between models
- **CPU-based FAISS**: Embeddings computed on CPU to free GPU memory for model inference
- **Gradient checkpointing**: Enabled during training to reduce activation memory
- **Q4_K_M quantization**: Ollama models use 4-bit quantization
- **Ollama single-model loading**: Only one model is loaded in GPU memory at a time

---

## Datasets

### VinDr-Mammo
- **Source:** PhysioNet (credentialed access required)
- **Action:** Manual download required; place extracted data in `data/raw/vindr_mammo/`
- **Classes:** BI-RADS 1–5 with 205 BI-RADS 4 cases requiring subcategory derivation
- **Preprocessing:** `python scripts/preprocess_data.py --dataset vindr_mammo --labels-csv path/to/labels.csv`

### DMID
- **Source:** Figshare (open access)
- **Action:** Run `python scripts/download_datasets.py --dataset dmid` for automated download (or manual if URL is not yet configured)
- **Note:** Free-text report parsing requires manual audit review (`data/audits/dmid_label_audit.csv`)
- **Preprocessing:** `python scripts/preprocess_data.py --dataset dmid`

---

## Models

| Model | Size | Ollama Tag | Context | CoT | Multi-Image | VRAM (Q4_K_M) |
|-------|------|------------|---------|-----|-------------|---------------|
| MedGemma | 4B | `medgemma:4b` | 128K | Yes (free-text) | Yes | ~4GB |
| LLaVA-Med | 7B | `llava-med:7b` | 4K | No | No | ~6GB |
| Qwen2.5-VL | 7B | `qwen2.5-vl:7b` | 32K | Yes (structured JSON) | Yes | ~6GB |

All models are served locally via Ollama and/or HuggingFace Transformers. On 12GB VRAM, run **one model at a time** via Ollama:

```powershell
ollama run medgemma:4b
# When done, stop to free memory:
ollama stop medgemma:4b
```

---

## Documentation

Start at [docs/README.md](docs/README.md): implementation spec ([docs/spec/technical-doc.md](docs/spec/technical-doc.md)),
thesis gap analysis ([docs/thesis/](docs/thesis/)), deployment guide, clinical validation protocol,
radiologist evaluation guide, and model cards.

## Safety & Limitations

See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for the complete list of documented limitations, including:
- Quality assessor trained on synthetic artifacts (requires real validation)
- BI-RADS 4 subcategories are proxy labels pending radiologist adjudication
- BI-RADS 5 conformal calibration is underpowered (safety rule used instead)
- DMID labels parsed from free text with variable confidence
- Demographic scope limited to Vietnamese (VinDr-Mammo) and Indian (DMID) populations
- RTX 5070 (Blackwell) requires CUDA 12.8 PyTorch wheels (see Quickstart)

---

## License & Ethics

This system is intended for research and clinical validation only. It must not be used for autonomous diagnostic decision-making without regulatory clearance and prospective clinical validation. All patient health information (PHI) remains local; no data is transmitted to external services.

---

## Citation

If you use this system in research, please cite the original BI-Mam paper and the underlying datasets (VinDr-Mammo, DMID) and models (MedGemma, LLaVA-Med, Qwen2.5-VL).
