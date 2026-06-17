# BI-Mam Deployment Guide

## Hardware Requirements

### Minimum Recommended
- **GPU**: NVIDIA GPU with 16GB VRAM (e.g., RTX 4080, A4000, or equivalent)
- **RAM**: 32GB system RAM
- **Storage**: 500GB SSD (NVMe recommended for DICOM I/O and model weights)
- **Network**: Local network access only (no external API calls; all processing is on-premises)
- **OS**: Linux (Ubuntu 22.04 LTS recommended) or macOS with Apple Silicon

### Production Recommended
- **GPU**: 24GB VRAM (e.g., RTX 4090, A5000, A10) for concurrent inference and multi-model serving
- **RAM**: 64GB system RAM
- **Storage**: 1TB NVMe SSD
- **Redundancy**: UPS for workstation; RAID 1 for data storage

## Step-by-Step Setup

### 1. Environment Preparation

```bash
# Clone the repository
git clone <repo-url> bimam
cd bimam

# Install Python 3.11 (exact version required)
# Ubuntu 22.04: sudo apt install python3.11 python3.11-dev python3.11-venv

# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Upgrade pip and install dependencies
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 2. Docker Compose Setup (Recommended for Production)

```bash
# Ensure Docker and Docker Compose are installed
# https://docs.docker.com/engine/install/ubuntu/

# Build and start all services
docker compose up -d

# Verify services are running
docker compose ps
curl http://localhost:8000/health
curl http://localhost:5000/health
curl http://localhost:11434/api/tags
```

### 3. Ollama Model Setup

```bash
# Run the setup script (downloads models, verifies availability)
./scripts/setup_ollama.sh

# If llava-med:7b is not in the official Ollama registry, follow the workaround:
# 1. Download the HuggingFace weights: microsoft/llava-med-7b
# 2. Convert to GGUF format using llama.cpp or similar tools
# 3. Create a Modelfile and import: ollama create llava-med:7b -f /path/to/Modelfile
# 4. Document the version in configs/ollama_model_versions.txt
```

### 4. Dataset Acquisition

#### VinDr-Mammo (PhysioNet — Credentialed Access Required)

1. Register at [https://physionet.org/](https://physionet.org/)
2. Complete the required credentialing training (CITI Program or equivalent).
3. Navigate to the VinDr-Mammo dataset page and sign the data use agreement.
4. Download the dataset using one of the following methods:
   - **Web UI**: Download via the dataset page and extract to `data/raw/vindr_mammo/`.
   - **wget (recommended for large datasets)**:
     ```bash
     wget -r -N -c -np --user YOUR_USERNAME --ask-password \
       https://physionet.org/files/vindr-mammo/1.0.0/
     ```
5. Verify the directory structure:
   ```bash
   ls data/raw/vindr_mammo/
   # Expected: patient directories containing DICOM files and metadata CSVs
   ```
6. Create the download flag:
   ```bash
   touch data/raw/vindr_mammo/download_complete.flag
   ```

#### DMID (Figshare — Open Access)

1. Download the DMID dataset from the official Figshare repository.
2. Extract to `data/raw/dmid/`.
3. Run the automated download script (if URL is configured):
   ```bash
   ./scripts/download_datasets.sh
   ```

### 5. Preprocessing

```bash
# Run preprocessing pipeline
./scripts/preprocess_data.sh

# This performs:
# - Patient-level stratified splitting (80/10/10)
# - BI-RADS 4 subcategory derivation (proxy labels flagged)
# - DMID free-text label audit (generates data/audits/dmid_label_audit.csv)
```

### 6. Build RAG Index

```bash
# Requires training split to be available and MammoCLIP/BiomedCLIP weights loaded
./scripts/build_rag_index.sh

# In practice, run the Python module:
# python -m src.stage2.embeddings \
#   --dataset vindr_mammo --split train \
#   --output data/embeddings/vindr_mammo_index/
```

### 7. Model Training (Fine-Tuning)

```bash
# Ensure MLflow server is running (docker compose up -d mlflow-server)
# Verify GPU access: nvidia-smi

./scripts/train_all_models.sh

# This trains 3 models × 3 seeds = 9 total runs under identical QLoRA configuration.
# Checkpoints are saved to src/stage3/checkpoints/
# MLflow logs are at http://localhost:5000
```

### 8. Conformal Calibration

```bash
# Calibrate on the validation set (must be done per dataset)
# This is typically done as part of the evaluation pipeline
# Use the API admin endpoint or run the Python module directly
```

### 9. Evaluation

```bash
# Run test set evaluation (single-evaluation guarantee enforced)
./scripts/evaluate_all.sh

# Results are saved to data/ and logged to MLflow
```

### 10. Radiologist Evaluation

```bash
# Generate the evaluation batch for external panel review
./scripts/run_radiologist_eval.sh

# Output is saved to data/radiologist_evaluation/
# Send the de-identified CSV/PDF to the panel coordinator
```

## Adding a New Dataset

1. Create a directory under `data/raw/{dataset_name}/`.
2. Implement a dataset loader in `src/data/dataset_loader.py` or as a custom module.
3. Create a metadata CSV mapping `patient_id` to `birads`, `density`, `finding_descriptors`, and `report_text`.
4. Generate patient-level splits:
   ```python
   from src.data.splitter import ProperValidationProtocol
   splitter = ProperValidationProtocol(seed=42)
   result = splitter.split(patient_ids, labels, dataset_name="new_dataset")
   splitter.save(result, "data/splits/")
   ```
5. Run the DMID label auditor pattern if the dataset uses free-text reports.
6. Build a new RAG index:
   ```python
   from src.stage2.embeddings import MammographyEmbeddingPipeline
   pipeline = MammographyEmbeddingPipeline()
   pipeline.build_index(training_cases, "data/embeddings/new_dataset_index/")
   ```
7. Calibrate the conformal predictor on the new validation set.
8. Update `configs/evaluation.yaml` with any dataset-specific screening targets.

## Updating Models

1. Add the new model entry to `configs/models.yaml` with all required fields:
   - `huggingface_model_id`
   - `ollama_model_tag` (if applicable)
   - `context_window`, `cot_compatible`, `rag_k_max`, `multi_image_support`
   - `qlora_target_modules`, `hidden_dim`
2. Update the VLM client in `src/models/vlm_client.py` if the model requires a custom loading or inference path.
3. Retrain all models using `scripts/train_all_models.sh` (identical training conditions per INV-8).
4. Update model cards in `docs/model_cards/`.
5. Re-run evaluation and conformal calibration.

## Triggering Re-Calibration

After adding new validation data or retraining models:

1. **Delete old calibration files**:
   ```bash
   rm data/splits/*_conformal.json
   ```
2. **Run calibration on the validation set**:
   ```bash
   python -c "
   from src.stage5.conformal_predictor import ClassConditionalConformal
   # Load val_probs, val_labels
   cp = ClassConditionalConformal()
   cp.calibrate(val_probs, val_labels, dataset_name='dataset_name')
   cp.save(Path('data/splits/dataset_name_conformal.json'))
   "
   ```
3. **Verify coverage** on the validation set before applying to test set.
4. **Never apply calibration from one dataset to another** (INV-6).

## Operational Monitoring

- **MLflow**: Review training and evaluation runs regularly. Set up alerts for unexpected metric drops.
- **Contradiction Rate**: Monitor the logical contradiction rate on validation data. If it exceeds 5%, flag the model as unsafe and halt deployment.
- **Under-Triage Rate**: Explicitly report and trend under-triage rate over time. Any increase should trigger a model review.
- **Disk Usage**: Model checkpoints and FAISS indices can be large. Schedule periodic cleanup of old experiment artifacts.
- **GPU Health**: Monitor GPU temperature and memory usage. OOM errors during VLM inference may require batch size reduction or model quantization.
- **Security**: Ensure the `API_ADMIN_TOKEN` is changed from the default. The API must not be exposed to the public internet without additional authentication layers.

## Troubleshooting

| Issue | Resolution |
|-------|------------|
| `ollama pull llava-med:7b` fails | Create custom Modelfile from HuggingFace weights (see `scripts/setup_ollama.sh`). |
| VinDr-Mammo download fails | Ensure PhysioNet credentialing is complete. Use `--ask-password` with `wget`. |
| FAISS index build OOM | Use `IndexIVFFlat` instead of `IndexFlatL2` for large datasets. Reduce embedding batch size. |
| QLoRA training fails with CUDA OOM | Reduce `batch_size` to 1, increase `gradient_accumulation_steps`, or use `bnb_4bit_compute_dtype=float16`. |
| Test set evaluation blocked by flag | Delete the flag file ONLY if you are re-running after a methodological change. Document the reason. |
| API returns 500 | Check `docker compose logs bimam-app` and `docker compose logs ollama-server`. |

## Security and Compliance

- **PHI Protection**: No patient data is transmitted to external services. All processing is local.
- **Access Control**: The `/calibrate` endpoint requires an admin token. Change the default in `.env`.
- **Audit Trail**: All MLflow runs, dataset splits, and evaluation flags are retained for reproducibility and audit.
- **Regulatory Note**: This system is intended for research and clinical validation only. It must not be used for autonomous diagnostic decision-making without regulatory clearance (e.g., FDA, CE Mark, or local equivalent).
