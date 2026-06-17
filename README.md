# BI-Mam: Multi-Model AI Pipeline for Mammography Report Generation

**Classification:** Implementation Specification | **Version:** 1.0

BI-Mam is a locally-deployed, privacy-preserving, multi-model AI pipeline for mammography report generation and BI-RADS classification. The system processes DICOM mammography images and produces structured clinical reports with uncertainty quantification and safety routing.

---

## System Overview

- **Target hardware:** Consumer-grade GPU workstation (minimum: 16GB VRAM, 32GB RAM, 500GB SSD)
- **Deployment:** Entirely on-premises with no external API calls
- **Primary models:** MedGemma (4B), LLaVA-Med (7B), Qwen2.5-VL (7B)
- **Primary datasets:** VinDr-Mammo (PhysioNet, credentialed) and DMID (Figshare, open access)
- **Output:** Validated JSON report conforming to the complete BI-RADS schema {0A, 0B, 0C, 1, 2, 3, 4A, 4B, 4C, 5}

---

## Quickstart

```bash
# 1. Clone and enter repository
cd bimam

# 2. Copy environment template
cp .env.example .env

# 3. Build and start services
docker compose up -d

# 4. Install Python dependencies (if not using Docker for dev)
pip install -r requirements.txt

# 5. Setup Ollama and pull models
./scripts/setup_ollama.sh

# 6. Download datasets (VinDr-Mammo requires manual credentialed download)
./scripts/download_datasets.sh

# 7. Run tests
pytest tests/ -v --cov=src

# 8. Start MLflow UI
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
├── scripts/                   # Setup and automation shell scripts
├── notebooks/                 # Jupyter analysis notebooks
├── tests/                     # Unit and integration tests
└── docs/                      # Guides, protocols, and model cards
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

- **Minimum:** NVIDIA GPU with 16GB VRAM, 32GB RAM, 500GB SSD
- **CUDA:** 12.1 or later
- **OS:** Linux (Ubuntu 22.04 recommended) or macOS with Apple Silicon

---

## Datasets

### VinDr-Mammo
- **Source:** PhysioNet (credentialed access required)
- **Action:** Manual download required; place extracted data in `data/raw/vindr_mammo/`
- **Classes:** BI-RADS 1–5 with 205 BI-RADS 4 cases requiring subcategory derivation

### DMID
- **Source:** Figshare (open access)
- **Action:** Run `./scripts/download_datasets.sh` for automated download
- **Note:** Free-text report parsing requires manual audit review (`data/audits/dmid_label_audit.csv`)

---

## Models

| Model | Size | Ollama Tag | Context | CoT | Multi-Image |
|-------|------|------------|---------|-----|-------------|
| MedGemma | 4B | `medgemma:4b` | 128K | Yes | Yes |
| LLaVA-Med | 7B | `llava-med:7b` | 4K | No | No |
| Qwen2.5-VL | 7B | `qwen2.5-vl:7b` | 32K | Structured JSON | Yes |

All models are served locally via Ollama and/or HuggingFace Transformers.

---

## Safety & Limitations

See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for the complete list of documented limitations, including:
- Quality assessor trained on synthetic artifacts (requires real validation)
- BI-RADS 4 subcategories are proxy labels pending radiologist adjudication
- BI-RADS 5 conformal calibration is underpowered (safety rule used instead)
- DMID labels parsed from free text with variable confidence
- Demographic scope limited to Vietnamese (VinDr-Mammo) and Indian (DMID) populations

---

## License & Ethics

This system is intended for research and clinical validation only. It must not be used for autonomous diagnostic decision-making without regulatory clearance and prospective clinical validation. All patient health information (PHI) remains local; no data is transmitted to external services.

---

## Citation

If you use this system in research, please cite the original BI-Mam paper and the underlying datasets (VinDr-Mammo, DMID) and models (MedGemma, LLaVA-Med, Qwen2.5-VL).
