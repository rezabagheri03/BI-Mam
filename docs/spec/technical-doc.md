# BI-Mam: Technical Implementation Documentation

**For Agentic LLM Execution**
**Classification: Implementation Specification**
**Version: 1.0**

---

## Preamble for Executing Agent

You are tasked with fully implementing the BI-Mam system as described in this document. This is a complete, production-grade implementation specification. You must write all code, create all configurations, set up all infrastructure, and validate all components. Do not ask for clarification on architectural decisions — they are specified herein. Where the specification provides options (e.g., MIL Option A vs B vs C), implement Option A as the default and stub the others. Use your best judgment for implementation details not explicitly specified, defaulting always to the more conservative, safer, or more clinically rigorous choice.

**Execution order matters.** Follow the phase sequence exactly. Do not skip phases. Do not proceed to the next phase until the current phase passes its validation gate.

---

## System Overview

**What you are building:** A locally-deployed, privacy-preserving, multi-model AI pipeline for mammography report generation and BI-RADS classification. The system processes DICOM mammography images and produces structured clinical reports with uncertainty quantification and safety routing.

**Target hardware:** Consumer-grade GPU workstation (minimum: 16GB VRAM, 32GB RAM, 500GB SSD). Must run entirely on-premises with no external API calls.

**Primary models:** MedGemma (4B), LLaVA-Med (7B), Qwen2.5-VL (7B) — all served locally via Ollama and/or HuggingFace Transformers.

**Primary datasets:** VinDr-Mammo (PhysioNet, credentialed access required) and DMID (Figshare, open access).

**Target clinical output:** A validated JSON report conforming to the complete BI-RADS schema {0A, 0B, 0C, 1, 2, 3, 4A, 4B, 4C, 5} with uncertainty quantification and radiologist routing decisions.

---

## Repository Structure

Create the following directory structure before writing any code:

```
bimam/
├── README.md
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── .env.example
├── mlflow/
│   └── mlflow.db
├── configs/
│   ├── models.yaml
│   ├── training.yaml
│   ├── evaluation.yaml
│   ├── prompts/
│   │   ├── four_view_composite.yaml
│   │   ├── single_view_mlo_right.yaml
│   │   ├── single_view_mlo_left.yaml
│   │   ├── single_view_cc_right.yaml
│   │   ├── single_view_cc_left.yaml
│   │   ├── bilateral_cc.yaml
│   │   ├── bilateral_mlo.yaml
│   │   ├── global_assessment.yaml
│   │   ├── patch_analysis.yaml
│   │   └── cot_steps.yaml
│   └── schemas/
│       └── output_schema.json
├── data/
│   ├── raw/
│   │   ├── vindr_mammo/
│   │   └── dmid/
│   ├── processed/
│   │   ├── vindr_mammo/
│   │   └── dmid/
│   ├── splits/
│   │   ├── vindr_mammo_splits.json
│   │   └── dmid_splits.json
│   ├── embeddings/
│   │   ├── vindr_mammo_index/
│   │   └── dmid_index/
│   └── audits/
│       └── dmid_label_audit.csv
├── src/
│   ├── __init__.py
│   ├── stage0/
│   │   ├── __init__.py
│   │   ├── quality_assessor.py
│   │   ├── prior_checker.py
│   │   └── additional_view_reasoner.py
│   ├── stage1/
│   │   ├── __init__.py
│   │   ├── dicom_loader.py
│   │   ├── multi_resolution_pipeline.py
│   │   └── mil_aggregator.py
│   ├── stage2/
│   │   ├── __init__.py
│   │   ├── embeddings.py
│   │   ├── rag_retriever.py
│   │   ├── dynamic_prompt_selector.py
│   │   └── token_manager.py
│   ├── stage3/
│   │   ├── __init__.py
│   │   ├── ordinal_probe.py
│   │   ├── loss_functions.py
│   │   ├── training.py
│   │   └── qlora_config.py
│   ├── stage4/
│   │   ├── __init__.py
│   │   ├── consistency_checker.py
│   │   ├── output_validator.py
│   │   └── report_evaluator.py
│   ├── stage5/
│   │   ├── __init__.py
│   │   └── conformal_predictor.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset_loader.py
│   │   ├── splitter.py
│   │   ├── birads4_deriver.py
│   │   └── label_auditor.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── vlm_client.py
│   │   └── model_registry.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   ├── screening_metrics.py
│   │   └── radiologist_protocol.py
│   ├── pipeline.py
│   └── utils/
│       ├── __init__.py
│       ├── dicom_utils.py
│       ├── logging_utils.py
│       └── mlflow_utils.py
├── scripts/
│   ├── setup_ollama.sh
│   ├── download_datasets.sh
│   ├── preprocess_data.sh
│   ├── build_rag_index.sh
│   ├── train_all_models.sh
│   ├── evaluate_all.sh
│   └── run_radiologist_eval.sh
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_quality_assessment_validation.ipynb
│   ├── 03_rag_retrieval_analysis.ipynb
│   ├── 04_training_curves.ipynb
│   ├── 05_conformal_calibration.ipynb
│   └── 06_radiologist_results.ipynb
├── tests/
│   ├── __init__.py
│   ├── test_stage0.py
│   ├── test_stage1.py
│   ├── test_stage2.py
│   ├── test_stage3.py
│   ├── test_stage4.py
│   ├── test_stage5.py
│   ├── test_pipeline_integration.py
│   ├── test_clinical_safety.py
│   └── fixtures/
│       ├── sample_dicom/
│       └── sample_outputs/
└── docs/
    ├── clinical_validation_protocol.md
    ├── radiologist_evaluation_guide.md
    ├── deployment_guide.md
    └── model_cards/
        ├── medgemma_4b.md
        ├── llava_med_7b.md
        └── qwen25_vl_7b.md
```

---

## Phase 0: Environment and Infrastructure Setup

### 0.1 Validation Gate

Before proceeding to Phase 1, all of the following must pass:

- [ ] Docker and Docker Compose operational
- [ ] Ollama running and serving at least one model
- [ ] Python environment with all dependencies installed and importable
- [ ] MLflow server accessible at localhost:5000
- [ ] GPU detected and accessible from PyTorch
- [ ] At least one DICOM file can be loaded and pixel array extracted

### 0.2 Base Environment Specification

**Python version:** 3.11 (exact)
**CUDA version:** 12.1 or later
**Operating system:** Linux (Ubuntu 22.04 recommended) or macOS with Apple Silicon

**Core dependencies to install:**

Install the following packages. Resolve version conflicts conservatively — prefer older stable versions when conflicts arise:

- `torch` with CUDA support (match your CUDA version)
- `torchvision`
- `transformers` (HuggingFace)
- `peft` (for QLoRA/LoRA)
- `bitsandbytes` (for 4-bit quantization)
- `accelerate`
- `datasets` (HuggingFace)
- `pydicom` (DICOM loading)
- `SimpleITK` (medical image processing)
- `Pillow` (image handling)
- `opencv-python`
- `numpy`
- `scipy`
- `scikit-learn`
- `pandas`
- `matplotlib`
- `seaborn`
- `pydantic` (v2)
- `outlines` (constrained decoding)
- `faiss-gpu` or `faiss-cpu` (vector similarity search)
- `mlflow`
- `tqdm`
- `PyYAML`
- `python-dotenv`
- `requests`
- `httpx`
- `ollama` (Python client)
- `open-clip-torch` (fallback embeddings)
- `sentence-transformers`
- `timm` (EfficientNet)
- `albumentations` (image augmentation)
- `pytest`
- `pytest-cov`
- `black`
- `isort`
- `mypy`

**Note on MammoCLIP:** The MammoCLIP model (Ghosh et al., MICCAI 2024) should be loaded from HuggingFace if available, or implemented using the open-clip-torch base with mammography-specific fine-tuning weights. If MammoCLIP weights are not publicly available at implementation time, use BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) as the documented fallback and flag this substitution clearly in the model card and all evaluation tables.

### 0.3 Ollama Setup

Write a shell script `scripts/setup_ollama.sh` that:

1. Checks if Ollama is installed; if not, downloads and installs it
2. Starts the Ollama service if not running
3. Pulls the following models:
   - `medgemma:4b` (or the closest available tag)
   - `llava-med:7b` (or closest available; note this may need to be pulled from a custom Modelfile if not in the official registry)
   - `qwen2.5-vl:7b`
4. Verifies each model responds to a test prompt
5. Logs all model versions to `configs/ollama_model_versions.txt` for reproducibility pinning

**Important:** If `llava-med:7b` is not available in the Ollama registry, create a Modelfile that wraps the HuggingFace `microsoft/llava-med-7b` weights. Document this workaround clearly.

### 0.4 Docker Configuration

Create a `docker-compose.yml` that defines the following services:

1. **`bimam-app`**: The main application container
   - Mount the `data/` directory as a volume
   - Mount the `configs/` directory as a volume
   - Expose port 8000 for a simple REST API
   - Pass GPU device access through

2. **`mlflow-server`**: MLflow tracking server
   - Use SQLite backend (`mlflow.db`)
   - Expose port 5000
   - Mount a volume for artifact storage

3. **`ollama-server`**: Ollama model server
   - Use the official Ollama Docker image
   - Expose port 11434
   - Mount a volume for model storage
   - Pass GPU access through

The `Dockerfile` for `bimam-app` should:
- Start from a CUDA-enabled PyTorch base image
- Install all Python dependencies from `requirements.txt`
- Copy the `src/` directory
- Set `PYTHONPATH` to include `src/`

### 0.5 Configuration Files

Create `configs/models.yaml` containing the model configuration registry. This file must encode all per-model parameters needed by the pipeline:

For each model (medgemma_4b, llava_med_7b, qwen25_vl_7b), specify:
- Display name and HuggingFace model ID
- Ollama model tag
- Context window size in tokens (medgemma: 128000, llava-med: 4096, qwen2.5-vl: 32768)
- Whether Chain-of-Thought is compatible (medgemma: true, llava-med: false, qwen2.5-vl: false)
- Preferred CoT format (medgemma: free_text, qwen2.5-vl: structured_json, llava-med: null)
- Maximum RAG examples (medgemma: 10, llava-med: 2, qwen2.5-vl: 5)
- Multi-image support flag (medgemma: true, qwen2.5-vl: true, llava-med: false)
- QLoRA target modules per model (see Section 4.9 of the paper)
- Hidden dimension size for the ordinal probe

Create `configs/training.yaml` containing shared QLoRA training parameters:
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Learning rate: 2e-4
- Batch size: 1
- Gradient accumulation steps: 8
- Optimizer: adamw_bnb_8bit
- Quantization: int4
- Early stopping patience: 3 (validation set)
- Maximum epochs: 20
- Random seeds: [42, 123, 456] (minimum 3 seeds required)
- Validation metric for early stopping: macro_f1

Create `configs/evaluation.yaml` containing:
- Primary metrics list and their configurations
- Conformal prediction coverage target: 0.90
- Conformal alpha: 0.10
- Minimum calibration samples per class: 200
- BI-RADS 5 safety threshold: 0.1
- Radiologist panel minimum size: 3
- Radiologist panel sample size: 100
- Sample stratification counts per BI-RADS class (as specified in paper)
- Screening metric targets (recall rate: 5-12%)

---

## Phase 1: Data Infrastructure

### 1.1 Validation Gate

Before proceeding to Phase 2, all of the following must pass:

- [ ] VinDr-Mammo and DMID data accessible in `data/raw/`
- [ ] All DICOM files loadable with pixel spacing metadata extractable
- [ ] Patient-level splits generated with no patient appearing in multiple splits (verified by assertion)
- [ ] Class distribution logged for each split
- [ ] BI-RADS 4 subcategory derivation runs on all 205 BI-RADS 4 cases
- [ ] DMID label audit CSV created with at least 100 manually reviewed entries
- [ ] Unit tests in `tests/test_stage0.py` and `tests/test_stage1.py` for data loading pass

### 1.2 Dataset Download Scripts

Write `scripts/download_datasets.sh`:

**For DMID:**
- Download from the Figshare repository (open access)
- Extract to `data/raw/dmid/`
- Verify file count and directory structure

**For VinDr-Mammo:**
- Print instructions for manual download from PhysioNet (credentialed access — cannot be automated)
- Verify that `data/raw/vindr_mammo/` exists and contains the expected directory structure
- Exit with a helpful error message if VinDr-Mammo is not present, explaining what credentials are needed

### 1.3 DICOM Loader

Implement `src/data/dataset_loader.py` containing a `DICOMLoader` class that:

**Required capabilities:**
- Loads a DICOM file given a file path and returns the pixel array as a numpy array
- Extracts and returns a metadata dictionary including at minimum: pixel spacing (mm/pixel), view position (CC/MLO), image laterality (L/R), study date, patient ID, image dimensions, photometric interpretation, and any available window center/width values
- Handles both grayscale and RGB DICOM files, normalizing to grayscale float32 in range [0, 1]
- Applies DICOM window leveling if window center/width are present in metadata
- Handles the `PhotometricInterpretation = MONOCHROME1` case (inverts pixel values so bright = tissue)
- Raises a descriptive exception if pixel spacing metadata is missing (this is required for the multi-resolution pipeline)

Also implement a `StudyLoader` class that:
- Given a patient ID and dataset path, loads all available views for that patient
- Returns a dictionary keyed by view identifier (right_cc, right_mlo, left_cc, left_mlo) with pixel arrays and metadata
- Detects which views are present and which are absent
- Handles incomplete studies (fewer than 4 views) gracefully by noting absent views

### 1.4 Dataset Splitter

Implement `src/data/splitter.py` containing `ProperValidationProtocol`:

**Exact requirements:**
- Accepts a list of patient IDs and their corresponding BI-RADS labels
- Implements stratified splitting at the **patient level** — the unit of stratification is the patient's BI-RADS label, not individual image labels
- Produces 80% train / 10% validation / 10% test splits
- Uses `StratifiedShuffleSplit` from scikit-learn with the specified two-step approach
- Accepts a random seed parameter (default 42)
- Returns a dictionary with keys 'train', 'validation', 'test' mapping to lists of patient IDs
- Includes an assertion that verifies zero overlap between all three splits
- Saves the split to `data/splits/{dataset_name}_splits.json` including patient IDs, class distribution per split, and the random seed used
- Logs split statistics (class counts per split, total counts) to stdout and to MLflow if a run is active

**The JSON file format must include:**
- The random seed
- Generation timestamp
- Per-split patient ID lists
- Per-split class distribution counts
- Dataset name and version

This JSON file is the reproducibility artifact. It must be committed to version control (the data is not; only the split IDs are).

### 1.5 BI-RADS 4 Subcategory Derivation

Implement `src/data/birads4_deriver.py` containing:

**`BIRADS4SubcategoryDeriver` class:**
- Implements the morphological rules from Section 4.3 of the paper
- Takes a list of finding descriptor strings and returns one of: '4A', '4B', '4C', or '4B_UNCERTAIN'
- All outputs are flagged with a `is_proxy_label: True` field in the metadata
- Results labeled '4B_UNCERTAIN' are written to a separate CSV file `data/audits/birads4_uncertain_cases.csv` for radiologist review
- Processes all 205 BI-RADS 4 cases in VinDr-Mammo and produces a mapping from case ID to proxy subcategory
- Reports the distribution of derived subcategories

**Important:** Every function that produces a proxy label must attach metadata indicating it is a proxy label requiring radiologist adjudication. This flag must propagate through all downstream uses of the label.

### 1.6 DMID Label Auditor

Implement `src/data/label_auditor.py` containing a `DMIDLabelAuditor` class that:

- Parses BI-RADS categories from DMID free-text reports using regex and keyword matching
- Parses density categories (A/B/C/D) from free-text reports
- Parses finding types (mass, calcification, asymmetry, architectural distortion) from free-text
- For each parsing decision, records:
  - The raw text span that was matched
  - The parsed value
  - A confidence flag: HIGH (unambiguous keyword), MEDIUM (inferred from context), LOW (ambiguous)
- Generates `data/audits/dmid_label_audit.csv` with one row per case containing all parsed values, confidence flags, and source text spans
- Reports extraction statistics: number of HIGH/MEDIUM/LOW confidence parses, number of failures
- If more than 15% of cases have LOW confidence parses, prints a prominent warning that DMID results should be treated with caution

**The audit CSV must be generated before any model evaluation on DMID.** Any evaluation that does not reference this audit as a limitation is methodologically invalid.

### 1.7 Synthetic Artifact Generator

Implement a utility in `src/utils/dicom_utils.py` for generating synthetic image quality artifacts to train the Stage 0A quality assessor:

- **Gaussian blur:** Apply with sigma sampled uniformly from [3, 10] pixels
- **Motion blur:** Apply directional kernel at angle sampled uniformly from [15, 45] degrees with length sampled from [10, 30] pixels
- **Positioning error:** Mask image edges with random width 15–25% of image dimension
- **Exposure error:** Apply gamma compression with γ sampled from [0.3, 0.5]

Each augmentation function must accept a numpy image array and return the augmented array. Include a function that randomly applies one of these artifacts to generate training pairs.

Document clearly in the source code: "Synthetic artifacts approximate but do not perfectly replicate real acquisition failures. The quality assessor trained on these artifacts requires validation on real rejected acquisitions before clinical deployment."

---

## Phase 2: Stage 0 — Quality and Completeness Assessment

### 2.1 Validation Gate

Before proceeding to Phase 3:

- [ ] Quality assessor achieves >85% accuracy on held-out synthetic artifacts
- [ ] Prior checker correctly identifies all five test cases in `tests/test_stage0.py`
- [ ] Additional view reasoner correctly identifies all CoT step 0 test cases
- [ ] All three branches return correctly structured output dictionaries
- [ ] A mammogram study can flow through all three branches and produce a combined Stage 0 result

### 2.2 Stage 0A: Image Quality Assessor

Implement `src/stage0/quality_assessor.py` containing `ImageQualityAssessor`:

**Architecture:**
- Use EfficientNet-B0 from the `timm` library as the backbone
- Modify the first convolutional layer to accept single-channel (grayscale) input
- Add a classification head that outputs 4 logits: [adequate, blur, position_error, exposure_error]
- The backbone should be initialized with ImageNet pretrained weights (adapting the first layer weights by averaging across the RGB channels)

**`assess_view(image_array)` method:**
- Accepts a 2D numpy array (single view)
- Returns a dictionary with keys: `quality_class` (string), `is_adequate` (bool), `confidence` (float), `quality_logits` (array)

**`assess_study(views_dict)` method:**
- Accepts the dictionary returned by `StudyLoader`
- Calls `assess_view` for each present view
- Returns a dictionary keyed by view name with per-view quality results
- Also returns a study-level `overall_adequate` flag: True only if all present views are adequate

**Training setup:**
- Write a training function that uses the synthetic artifact generator to create training pairs
- Use the adequate mammograms from VinDr-Mammo as the "adequate" class (negative class)
- Generate balanced batches with equal numbers of each artifact type
- Use cross-entropy loss
- Train for up to 20 epochs with early stopping on validation F1
- Save checkpoint to `src/stage0/checkpoints/quality_assessor.pth`

**Critical limitation comment in code:** Include a docstring or comment block stating: "This model is trained on synthetic artifacts and must be validated on real rejected acquisitions (minimum n=50 from an IRB-approved clinical source) before any deployment claim. Results on synthetic validation sets do not guarantee performance on real quality failures."

### 2.3 Stage 0B: Prior Comparison Checker

Implement `src/stage0/prior_checker.py` containing `PriorComparisonChecker`:

This is a rule-based system with no neural network components. Implement it as a deterministic function:

**`check(patient_id, detected_findings, patient_database)` method:**
- `detected_findings`: list of finding descriptor strings
- `patient_database`: an object with a `has_prior_study(patient_id)` method and a `get_prior_study_date(patient_id)` method
- Returns a dictionary with: `birads_0b` (bool), `reason` (str or None), `findings_requiring_comparison` (list), `action` (str or None)

**Findings that require prior comparison** (complete list from paper): asymmetry, focal_asymmetry, global_asymmetry, architectural_distortion, new_density, developing_asymmetry. Treat any finding descriptor containing these substrings (case-insensitive) as requiring comparison.

**Patient database interface:** Create a simple `PatientDatabase` class that reads from a CSV file or JSON file mapping patient IDs to their study history. For testing, create an in-memory version.

### 2.4 Stage 0C: Additional View Reasoner

Implement `src/stage0/additional_view_reasoner.py` containing `AdditionalViewReasoner`:

This component provides the CoT Step 0 prompt text. It does not itself call the VLM — that is the pipeline's responsibility. Instead, it:

**`get_step0_prompt()` method:**
- Returns the full text of the Step 0 CoT prompt exactly as specified in the paper (Section 4.4)
- The prompt instructs the model to assess whether all findings can be fully characterized from the available views

**`parse_step0_response(response_text, detected_findings)` method:**
- Parses the VLM's response to Step 0
- Determines whether the model indicated additional views are needed
- If yes, extracts: what type of additional imaging is needed and for which region
- Returns a dictionary with: `birads_0c` (bool), `additional_imaging_type` (str or None), `target_region` (str or None), `characterization_complete` (bool)

### 2.5 Stage 0 Integration

Create a `Stage0Orchestrator` class in `src/stage0/__init__.py` that:

- Runs Branch 0A on all views independently
- If any view is technically inadequate, returns BI-RADS 0A immediately without running further stages
- If 0A passes, runs Branch 0B (rule-based, no VLM call needed)
- If 0B indicates prior needed, returns BI-RADS 0B immediately
- If 0B passes, provides the Step 0 prompt for inclusion in the VLM call (Stage 2 will inject this into the prompt)
- After the VLM call in Stage 2, parses the Step 0 response to determine if 0C applies
- Returns a `Stage0Result` dataclass with all branch outcomes and a final `proceed` flag

---

## Phase 3: Stage 1 — Multi-Resolution DICOM Pipeline

### 3.1 Validation Gate

Before proceeding to Phase 4:

- [ ] The two-pass pipeline runs on a VinDr-Mammo study and produces both a global report structure and patch reports
- [ ] Pixel spacing is correctly read from DICOM metadata
- [ ] A 40mm patch at 0.085mm/pixel produces a ~470×470 pixel patch before resizing
- [ ] The MIL Option A sequential approach produces per-view assessments that are structurally distinct
- [ ] Unit tests for patch extraction verify correct physical dimensions
- [ ] The pipeline handles missing views gracefully (DMID single-view case)

### 3.2 Multi-Resolution Pipeline

Implement `src/stage1/multi_resolution_pipeline.py` containing `MultiResolutionMammoPipeline`:

**Pass 1 — Global Assessment:**
- Compose available views into a 512×512 composite image
- For VinDr-Mammo (4 views): arrange as 2×2 grid (top row: CC views, bottom row: MLO views)
- For single-view images: use the single view resized to 512×512
- Return candidate regions as a list of dictionaries, each with: `view` (str), `approximate_location` (tuple of relative x,y coordinates in [0,1] range), `finding_type` (str), `confidence` (float)

**Pass 2 — High-Resolution Patch Analysis:**
- For each candidate region from Pass 1, extract the corresponding region from the native-resolution DICOM image
- Use pixel spacing from DICOM metadata to compute the patch size in pixels for a 40mm physical patch
- If pixel spacing is not available in metadata, use a default of 0.085 mm/pixel and flag this assumption in the output
- Resize the extracted patch to 512×512 using Lanczos interpolation (INTER_LANCZOS4)
- Document in the code why Lanczos is used: minimal aliasing for upscaling, preserving high-frequency information (microcalcification edges)

**`extract_roi_patch(image, center_relative, patch_size_mm, pixel_spacing)` method:**
- `center_relative`: (x, y) coordinates as fractions of image dimensions [0,1]
- Returns the patch as a numpy array
- Handles boundary cases where the patch would extend beyond the image edge (clip to image boundaries)

**`create_composite(views_dict, size)` method:**
- Handles variable numbers of views (1, 2, or 4)
- Always documents in the composite metadata how many views were composited

**`synthesize_reports(global_report, patch_reports, patient_metadata)` method:**
- Merges the findings from all passes into a single structured finding dictionary
- Patch findings take precedence over global findings for morphological detail
- Returns the merged structure for use in Stage 2 prompt construction

### 3.3 MIL Aggregator

Implement `src/stage1/mil_aggregator.py` containing all three MIL options:

**Option A — Sequential VLM Calls (default):**

`SequentialMILAggregator` class:
- Takes the VLM client and a list of views
- Makes one VLM call per view with a view-specific prompt
- Makes a final synthesis VLM call with all per-view findings as context
- The synthesis prompt explicitly asks: "Which view drove this finding? Is the finding confirmed in the orthogonal projection?"
- Returns per-view findings, synthesis finding, driving view identification, and orthogonal confirmation status

**Option B — Multi-Image Prompt (stub, mark as TODO):**

`MultiImageMILAggregator` class:
- Stub implementation that raises `NotImplementedError` with a message explaining this requires multi-image VLM support
- Include a comment explaining which models support this (MedGemma, Qwen2.5-VL)

**Option C — Attention MIL (full implementation as described in paper):**

`AttentionMILAggregator` class:
- Implements the `nn.MultiheadAttention`-based aggregator from Section 4.6
- `forward(view_embeddings)`: accepts tensor of shape [batch, n_views, embed_dim]
- Returns: class probabilities, attention weights, driving view identification, view importance scores
- The attention weights provide the explainability output: view attribution percentages

**Factory function `create_mil_aggregator(option, **kwargs)`:**
- Returns the appropriate aggregator based on the option string ('A', 'B', 'C')
- Default is 'A'

---

## Phase 4: Stage 2 — RAG and Dynamic Prompting

### 4.1 Validation Gate

Before proceeding to Phase 5:

- [ ] MammoCLIP (or BiomedCLIP fallback) loads and produces embeddings for a test image
- [ ] FAISS index builds from VinDr-Mammo training split without including validation or test data
- [ ] MMR retrieval returns diverse examples and avoids retrieval collapse
- [ ] `DynamicPromptSelector` correctly identifies geometry for all DMID test cases
- [ ] `DynamicPromptSelector` correctly identifies geometry for VinDr-Mammo composite test cases
- [ ] All 7 prompt templates are loaded from YAML and populated correctly
- [ ] Token budget is correctly computed and respected for all three models
- [ ] Constrained decoding schema compiles without errors

### 4.2 Embedding Pipeline

Implement `src/stage2/embeddings.py` containing `MammographyEmbeddingPipeline`:

**Primary embedding model:** MammoCLIP from HuggingFace. If not available, use BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`). Document the substitution clearly.

**`embed_image(image_array)` method:**
- Preprocesses the image for the CLIP model (resize, normalize)
- Returns a normalized embedding vector as numpy array

**`embed_text(report_text)` method:**
- Tokenizes and encodes the text
- Returns a normalized embedding vector as numpy array

**`embed_multimodal(image_array, report_text, alpha=0.6)` method:**
- Computes weighted combination: alpha * image_embedding + (1-alpha) * text_embedding
- L2-normalizes the result
- The alpha=0.6 weighting gives slightly more weight to the image (query is primarily visual)

**`build_index(training_cases, index_path)` method:**
- Takes a list of training cases (each with image, report, BI-RADS label, patient ID)
- Computes multimodal embeddings for each case
- Builds a FAISS index (use `IndexFlatL2` for correctness, or `IndexIVFFlat` for speed if >10,000 cases)
- Saves the index to disk at `index_path`
- Also saves a metadata CSV mapping index position to patient ID, BI-RADS class, and case-level metadata

**Critical:** The index must only contain training split cases. Validate this by checking that no validation or test patient IDs appear in the index metadata before saving.

### 4.3 RAG Retriever

Implement `src/stage2/rag_retriever.py` containing `ClinicalConditionalMMRRetriever`:

**`retrieve(query_embedding, query_metadata, k=5)` method:**

Implement the full clinically conditional MMR algorithm from Section 4.7:

1. Compute cosine similarities between query embedding and all index embeddings
2. Retrieve top-20 candidates by pure similarity
3. Check for retrieval collapse: if ≥18/20 candidates are from the same BI-RADS class, set `collapse_detected = True`
4. If no collapse: run standard MMR with lambda_param=0.7
5. If collapse detected: identify the dominant class, look up adjacent BI-RADS classes using the adjacency map from the paper, enforce minimum 3 examples from the primary class and up to 2 from adjacent classes, then complete with MMR

**Standard MMR implementation:**
- Start with the most similar candidate
- Iteratively add candidates that maximize: lambda * similarity_to_query - (1-lambda) * max_similarity_to_selected
- Continue until k candidates are selected

**Return format:**
- List of k retrieved cases, each with: patient_id, birads_class, report_text, image_path, similarity_score, diversity_score
- A `collapse_detected` flag
- A `diversity_strategy` field indicating which strategy was used

### 4.4 Dynamic Prompt Selector

Implement `src/stage2/dynamic_prompt_selector.py` containing `DynamicPromptSelector`:

**`detect_geometry(image_path, dataset_name, dicom_metadata)` method:**

Follow the three-priority detection logic from Section 4.7:

1. **Priority 1 (DICOM metadata):** Extract `ViewPosition` (CC/MLO) and `ImageLaterality` (L/R) from DICOM metadata. If both are present and unambiguous, construct the geometry code directly.

2. **Priority 2 (Dataset heuristics):** If DICOM metadata is missing or ambiguous, apply dataset-specific rules. VinDr-Mammo always produces four_view_composite. DMID requires parsing the filename or accompanying metadata CSV.

3. **Priority 3 (Aspect ratio fallback):** Use image aspect ratio as a last resort. Document this as unreliable and flag the output.

Return the geometry code string and a `detection_confidence` field: 'dicom_metadata' | 'dataset_heuristic' | 'aspect_ratio_fallback'.

**`get_prompt(geometry_code)` method:**
- Loads the corresponding YAML template from `configs/prompts/`
- Returns the populated prompt string

**Prompt YAML format:** Each prompt YAML file contains a `template` key with the prompt text. Prompts may use template variables like `{rag_examples}`, `{step0_instruction}`, `{cot_instruction}` that are filled in by the token manager.

**Write all 7 prompt YAML files** with clinically accurate content:
- `four_view_composite.yaml`: Instructs model to analyze all four views, compare bilateral findings, identify the driving view
- `single_view_mlo_right.yaml`: Explicitly prohibits references to absent views (as specified in paper)
- `single_view_mlo_left.yaml`: Same structure for left MLO
- `single_view_cc_right.yaml`: Same structure for right CC
- `single_view_cc_left.yaml`: Same structure for left CC
- `bilateral_cc.yaml`: Two views present, MLO absent
- `bilateral_mlo.yaml`: Two views present, CC absent

Each single-view prompt must contain explicit prohibitions against hallucinating absent views and must instruct the model to note the single-view limitation in the report.

### 4.5 Token Manager

Implement `src/stage2/token_manager.py` containing `ModelAwarePromptManager`:

**`build_prompt(model_name, geometry_code, rag_examples, stage0_result, cot_style)` method:**

- Load the base prompt template for the geometry
- Add CoT instructions only if `MODEL_CONFIGS[model_name]['cot_compatible']` is True
- For Qwen2.5-VL: use structured JSON CoT format (the reasoning steps are encoded as a JSON schema to fill in, not free-text instructions)
- For LLaVA-Med: omit CoT entirely; use a compact direct-answer prompt
- Add RAG examples up to the model's `rag_k_max` limit
- Count tokens using the model's tokenizer (load tokenizer from HuggingFace)
- If token budget would be exceeded: first reduce RAG examples, then shorten CoT instructions, never truncate the base clinical instruction
- Return the final assembled prompt and a metadata dictionary with: final token count, number of RAG examples included, CoT included flag, any truncation warnings

**`estimate_tokens(text, model_name)` method:**
- Uses the model's HuggingFace tokenizer for accurate token counts
- Caches tokenizers in memory to avoid repeated loading

### 4.6 Constrained Decoding

Implement constrained JSON decoding in `src/stage2/__init__.py`:

Use the `outlines` library to constrain the VLM output to valid JSON matching the `BIMamOutput` Pydantic schema defined in Stage 4.

The constrained decoding wrapper should:
- Accept a prompt and a Pydantic model class
- Return a parsed instance of that class (not a raw string)
- If the Outlines library fails (e.g., not compatible with the Ollama backend), fall back to: generate unconstrained text, then extract the first valid JSON block, then validate with Pydantic
- Log which decoding method was used for every inference call (for reliability analysis)

---

## Phase 5: Stage 3 — Classification

### 5.1 Validation Gate

Before proceeding to Phase 6:

- [ ] `OrdinalBIRADSProbe` produces valid probability distributions (sum to 1.0) for all inputs
- [ ] `ClinicallyWeightedFocalLoss` produces higher loss for clinically distant errors than nearby errors (verified by unit test)
- [ ] QLoRA configuration loads without errors for all three models
- [ ] Training loop runs for at least 2 epochs on a small subset of VinDr-Mammo without errors
- [ ] Early stopping triggers correctly after patience=3 epochs without validation improvement
- [ ] Checkpoint saved at best validation macro F1
- [ ] Training with 3 different seeds produces 3 separate checkpoints
- [ ] MLflow logs all training metrics correctly

### 5.2 Ordinal BI-RADS Probe

Implement `src/stage3/ordinal_probe.py` containing `OrdinalBIRADSProbe`:

**Class mapping:** The 10 BI-RADS classes {0A, 0B, 0C, 1, 2, 3, 4A, 4B, 4C, 5} are mapped to ordinal indices {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}. This mapping must be stored as a class-level constant and used consistently throughout the codebase. Include a reverse mapping.

**Architecture:** Cumulative Link Model (also called proportional odds logistic regression with neural features):
- Linear layer: hidden_dim → 1 (produces a single logit)
- n_classes - 1 = 9 learnable threshold parameters (stored as raw values to be transformed)
- Thresholds are monotonicity-constrained: apply softplus then cumulative sum to raw parameters to ensure θ₀ < θ₁ < ... < θ₈
- Cumulative probabilities: P(Y ≤ k) = sigmoid(θₖ - logit)
- Class probabilities: P(Y = k) = P(Y ≤ k) - P(Y ≤ k-1) with P(Y ≤ -1) = 1 and P(Y ≤ 9) = 0

**`forward(hidden_state)` method:**
- Returns a dictionary with: `class_probabilities` (tensor, shape [batch, 10]), `predicted_class` (tensor, shape [batch]), `predicted_birads` (list of BI-RADS string labels), `cumulative_probabilities` (tensor, shape [batch, 9])

**`get_hidden_state(vlm_model, input_ids, attention_mask, pixel_values)` static method:**
- Extracts the final hidden state from the VLM's last layer
- Note: This requires HuggingFace inference, not Ollama. When using Ollama for report generation, classification uses a separate HuggingFace model instance.
- Returns tensor of shape [batch, hidden_dim]

### 5.3 Loss Functions

Implement `src/stage3/loss_functions.py`:

**`ClinicallyWeightedFocalLoss`:**
- Original VinDr-Mammo class counts (from paper): {1: 3331, 2: 1167, 3: 242, 4: 205, 5: 55}
- For the expanded 10-class schema including BI-RADS 0 subtypes: estimate counts based on the known 5–15% recall rate in real screening. Document these estimates as approximations.
- Focal loss formula: loss = -α_t × (1 - p_t)^γ × log(p_t), where γ=2.0 and α_t is the class weight
- Implement as an `nn.Module`

**`QuadraticWeightedKappaLoss`:**
- Construct the weight matrix W where W[i,j] = (i-j)² / (n_classes-1)²
- Loss = sum over classes of predicted_probability × weight
- This directly penalizes clinically distant predictions more than nearby ones
- Implement both as a differentiable loss function for training and as an evaluation metric

**Hybrid loss:** Use a weighted combination of both losses for training: 0.5 × focal_loss + 0.5 × qwk_loss. The balance weight should be configurable in `configs/training.yaml`.

### 5.4 QLoRA Training

Implement `src/stage3/training.py` containing `BIMamTrainer`:

**`setup_qlora(model_name, base_model)` method:**
- Load the model-specific LoRA target modules from `configs/models.yaml`
- Apply `BitsAndBytesConfig` for 4-bit quantization
- Apply `LoraConfig` with the shared hyperparameters from `configs/training.yaml`
- Use PEFT's `get_peft_model` to wrap the base model
- Attach the `OrdinalBIRADSProbe` to the model's output
- Return the PEFT-wrapped model with attached probe

**`train(model_name, train_loader, val_loader, seed)` method:**
- Sets random seed for reproducibility (Python, NumPy, PyTorch, CUDA)
- Trains with the hybrid loss function
- Evaluates on validation set after each epoch
- Implements early stopping: tracks validation macro F1 for the last `patience` epochs; stops and restores best checkpoint if no improvement
- Saves checkpoint at best validation macro F1 to `src/stage3/checkpoints/{model_name}_seed{seed}.pth`
- Logs to MLflow: loss per step, validation metrics per epoch, learning rate, epoch number

**`train_all_models(train_loader, val_loader)` method:**
- Calls `train` for each of the 3 models × 3 seeds = 9 total training runs
- All runs use **identical** training configuration (verifiable by logging the config hash)
- Reports mean ± std across seeds for each model

**CRITICAL INVARIANT:** The test set must not be touched during any training run. Implement an assertion that verifies the test set loader is not passed to any training function. The test set evaluation function must be separate from the training code.

### 5.5 QLoRA Configuration

Implement `src/stage3/qlora_config.py` containing the configuration utilities:

- A function that loads and validates the QLoRA config from `configs/training.yaml`
- A function that produces the BitsAndBytesConfig object
- A function that produces the LoraConfig object for a given model name
- A function that logs the complete configuration to MLflow (so every training run is reproducible)

---

## Phase 6: Stage 4 — Report Generation with Guardrails

### 6.1 Validation Gate

Before proceeding to Phase 7:

- [ ] `MedNLIConsistencyChecker` correctly identifies all obvious contradiction test cases
- [ ] `BIMamOutput` Pydantic model rejects invalid BI-RADS values
- [ ] `BIMamOutput` Pydantic model rejects invalid density values
- [ ] `StructuredMammographyEvaluator` computes all required metrics without errors
- [ ] Contradiction rate on synthetic test cases is measured and logged
- [ ] Unit tests in `tests/test_stage4.py` pass

### 6.2 MedNLI Consistency Checker

Implement `src/stage4/consistency_checker.py` containing `MedNLIConsistencyChecker`:

**Rule-based fast checks (must run first, before any NLI model call):**

Check for these specific contradictions:
- Findings contain "no findings" or "normal" AND BI-RADS is 4A, 4B, 4C, or 5
- Findings contain "healthy" or "unremarkable" AND BI-RADS is 4 or 5
- Suspicion is "healthy" AND BI-RADS is 4A, 4B, 4C, or 5
- Suspicion is "suspicious" AND BI-RADS is 1 or 2
- BI-RADS is 5 AND report does not mention biopsy or highly suspicious
- BI-RADS is 0A, 0B, or 0C AND suspicion is not "incomplete"

**NLI model check (for ambiguous cases):**
- Use a lightweight NLI model (e.g., `cross-encoder/nli-deberta-v3-small`) to check entailment
- Convert BI-RADS to a clinical hypothesis string: e.g., BI-RADS 4C → "This mammogram shows high suspicion for malignancy, with malignancy probability between 50 and 95 percent."
- Run NLI: premise = findings text, hypothesis = BI-RADS hypothesis
- If result is CONTRADICTION: flag the output

**`check_consistency(findings, birads, suspicion)` method:**
- Returns: `(is_consistent: bool, contradiction_type: str or None)`
- Contradiction types: 'RULE_NORMAL_HIGH_BIRADS', 'RULE_BIRADS_SUSPICION_MISMATCH', 'RULE_ZERO_NOT_INCOMPLETE', 'NLI_CONTRADICTION', 'NONE'

**Logical contradiction rate reporting:** Provide a method that, given a list of outputs, computes and returns the contradiction rate. This must be reported as a primary safety metric in all evaluation tables.

### 6.3 Output Validator

Implement `src/stage4/output_validator.py` containing the Pydantic schema and validation:

**`BIMamOutput` Pydantic model:** Define all fields as specified in the complete output schema (Section 6 of the paper). Use `Literal` types for constrained fields. Add field validators as described. Include the nested models for study_metadata, image_quality, completeness_assessment, findings, assessment, temporal_comparison, uncertainty, consistency_check, and explainability.

**Post-processing function `derive_suspicion_from_birads(birads_code)`:**
- Implements the deterministic mapping from BI-RADS to suspicion
- This function is the ONLY source of the suspicion field — it must never be generated directly by the VLM or used as a classification target
- Document this clearly: "Suspicion is derived deterministically from BI-RADS. It is not a model output."

**`validate_output(raw_dict)` function:**
- Attempts to parse `raw_dict` into `BIMamOutput`
- On failure: logs the validation error, returns None and a structured error report
- On success: runs the MedNLI consistency check and adds the result to the output
- Overwrites the `suspicion` field with the deterministically derived value (regardless of what the model generated)

### 6.4 Report Evaluator

Implement `src/stage4/report_evaluator.py` containing `StructuredMammographyEvaluator`:

**Metrics to implement:**

1. **Density linear kappa:** Cohen's kappa with linear weights for A/B/C/D ordinal labels
2. **BI-RADS QWK:** Quadratic-weighted kappa on the 10-class schema
3. **Finding F1 per type:** For each of mass, calcification, asymmetry, architectural_distortion — compute binary F1 for presence/absence based on the structured fields
4. **Clinical BERTScore:** Use `allenai/scibert_scivocab_uncased` (not general `bert-base-uncased`) for the findings narrative. Note clearly that RadGraph cannot be applied to mammography reports.
5. **Internal consistency rate:** Fraction of outputs where `internal_consistency` is True
6. **Under-triage rate:** Fraction of true BI-RADS 4C/5 cases assigned BI-RADS 3 or lower
7. **Sensitivity for high-suspicion at 90% specificity:** Compute ROC curve, find operating point at 90% specificity, report sensitivity

**`evaluate_dataset(generated_outputs, reference_outputs)` method:**
- Computes all metrics above
- Returns a structured dictionary of all metric values
- Also returns a per-case breakdown for error analysis

**Note on Suspicion task:** Do not include any metric for the Suspicion field in the evaluation output. Include a comment: "Suspicion is excluded from evaluation because it is a deterministic function of BI-RADS and provides zero independent information about model capability."

---

## Phase 7: Stage 5 — Uncertainty Quantification and Routing

### 7.1 Validation Gate

Before proceeding to Phase 8:

- [ ] Conformal predictor calibrates without errors on validation set
- [ ] Coverage guarantee is verified empirically on validation set (≥90% for reliable classes)
- [ ] BI-RADS 5 safety rule triggers correctly: any p(BI-RADS 5) > 0.1 routes to urgent human review
- [ ] Routing decisions match expected behavior for all test cases in `tests/test_stage5.py`
- [ ] Calibration is dataset-specific: VinDr-Mammo calibration must not be applied to DMID

### 7.2 Class-Conditional Conformal Predictor

Implement `src/stage5/conformal_predictor.py` containing `ClassConditionalConformal`:

**`calibrate(cal_softmax_probs, cal_labels, alpha=0.10)` method:**

For each BI-RADS class:
- Count calibration samples for that class
- If count ≥ 200: compute the nonconformity scores (1 - p(true_class)), find the quantile at level ⌈(n+1)(1-α)⌉/n, store as the threshold for that class, add class to `reliable_classes`
- If count < 200: set threshold to None, log a warning, use the safety rule instead

**Explicit handling of BI-RADS 5:**
- Even if n ≥ 200 (unlikely given 55 total cases), add a note that BI-RADS 5 calibration is unreliable at this sample size
- Always apply the safety rule for BI-RADS 5: if softmax probability for class 5 exceeds 0.1, add it to the prediction set and route to urgent human review

**`predict_set(softmax_probs)` method:**
- For each class in `reliable_classes`: include in prediction set if (1 - p(class)) ≤ threshold
- For each class NOT in `reliable_classes`: include if p(class) > 0.1
- Apply routing logic:
  - If '4C' or '5' appear in prediction set → `urgent_human_review`
  - Else if |prediction_set| == 1 and the single class is benign (1, 2) → `auto_proceed`
  - Else if |prediction_set| ≤ 2 → `radiologist_review_recommended`
  - Else → `radiologist_review_required`

**`validate_coverage(val_softmax_probs, val_labels)` method:**
- Computes empirical coverage: fraction of cases where true label is in prediction set
- Reports this per class and overall
- Flags any class where coverage is below 0.90 - 0.05 = 0.85 (accounting for finite sample error)

**Dataset isolation invariant:** The calibration must be stored separately per dataset. Add an assertion that prevents applying VinDr-Mammo calibration thresholds to DMID predictions or vice versa.

---

## Phase 8: Full Pipeline Integration

### 8.1 Validation Gate

Before proceeding to Phase 9:

- [ ] End-to-end pipeline processes a complete VinDr-Mammo study (4 views) without errors
- [ ] End-to-end pipeline processes a DMID single-view image without errors
- [ ] Output JSON validates against `BIMamOutput` Pydantic schema
- [ ] Pipeline logs a complete MLflow run with all intermediate artifacts
- [ ] All 5 stages are exercised and their outputs are visible in the final output
- [ ] Integration tests in `tests/test_pipeline_integration.py` pass

### 8.2 Main Pipeline

Implement `src/pipeline.py` containing `BIMamPipeline`:

**`__init__(model_name, dataset_name, device)` method:**
- Loads all stage components
- Loads the appropriate QLoRA checkpoint for the given model (uses the checkpoint with best validation performance averaged across seeds)
- Loads the FAISS index for the given dataset
- Loads the conformal predictor calibrated on the validation set for the given dataset
- Logs the complete configuration to MLflow

**`process_study(patient_id, dicom_paths, patient_metadata)` method:**

Execute all stages in sequence:

1. **Stage 0:** Run `Stage0Orchestrator`. If BI-RADS 0A, 0B is determined, skip stages 1–3, go directly to Stage 4 to generate the appropriate report.

2. **Stage 1:** Run `MultiResolutionMammoPipeline`. Collect candidate findings and patch analyses. Run MIL aggregation (Option A by default).

3. **Stage 2:** Run `DynamicPromptSelector` to get geometry code. Build prompt with `ModelAwarePromptManager` including RAG examples, CoT instructions (model-appropriate), and Stage 0C instruction. Call the VLM (Ollama for report generation, HuggingFace for hidden state extraction). Parse Stage 0C response. Validate JSON output with constrained decoding.

4. **Stage 3:** Extract hidden state from HuggingFace model instance. Run `OrdinalBIRADSProbe`. Get class probabilities and predicted BI-RADS.

5. **Stage 4:** Run `MedNLIConsistencyChecker`. Validate with Pydantic. Derive suspicion deterministically. Assemble final output dictionary.

6. **Stage 5:** Run `ClassConditionalConformal.predict_set`. Attach prediction set and routing decision to output.

7. **Return:** Validated `BIMamOutput` instance with complete provenance metadata (which model was used, which prompt template, which RAG examples were retrieved, processing time, GPU memory used).

**Error handling:** Every stage should have a try-except that logs the error and either re-raises (for fatal errors) or returns a degraded output with an explicit flag indicating which stage failed.

### 8.3 VLM Client

Implement `src/models/vlm_client.py` containing `VLMClient`:

**Dual-mode operation:**
- Ollama mode: for fast report generation, uses the Ollama REST API
- HuggingFace mode: for hidden state extraction (required by the ordinal probe), uses `transformers`
- The client automatically uses the correct mode based on what's being requested

**`generate_report(prompt, images, model_name)` method:**
- In Ollama mode: sends the prompt and base64-encoded images to the Ollama API
- Returns the generated text

**`get_hidden_state(input_ids, attention_mask, pixel_values, model_name)` method:**
- In HuggingFace mode: runs forward pass, extracts last hidden state at the final token position
- Returns tensor of shape [batch, hidden_dim]

**Rate limiting and retry:** Implement exponential backoff with jitter for Ollama API calls. Maximum 3 retries with delays of 1s, 2s, 4s.

---

## Phase 9: Evaluation Framework

### 9.1 Validation Gate

Before proceeding to Phase 10:

- [ ] All classification metrics compute correctly on synthetic test data
- [ ] Under-triage rate correctly identifies all 4C/5 cases classified as ≤3
- [ ] Screening metrics compute without errors
- [ ] The radiologist protocol document is complete and usable
- [ ] Test set evaluation runs exactly once (enforced by a flag in the evaluation script)

### 9.2 Metrics

Implement `src/evaluation/metrics.py`:

**For BI-RADS classification:**
- `quadratic_weighted_kappa(y_true, y_pred, n_classes=10)`: Using sklearn's implementation or manual computation with the weight matrix
- `under_triage_rate(y_true, y_pred)`: Fraction of true {4C, 5} cases predicted as {0A, 0B, 0C, 1, 2, 3, 4A, 4B}
- `sensitivity_at_specificity(y_true, y_scores, target_specificity=0.90)`: Compute ROC curve, find threshold at target specificity, return sensitivity
- `auprc(y_true, y_scores)`: Area under precision-recall curve using sklearn

**For density:**
- `linear_weighted_kappa(y_true, y_pred)`: Kappa with linear weights for A/B/C/D ordinal labels

**For calibration:**
- `expected_calibration_error(y_true, y_prob, n_bins=10)`: ECE computation with equal-width bins
- `brier_score(y_true, y_prob)`: For the binary high-suspicion (4C/5 vs. rest) task
- `reliability_diagram(y_true, y_prob, n_bins=10, save_path)`: Generate and save reliability diagram

**Screening metrics** in `src/evaluation/screening_metrics.py`:
- `recall_rate(predictions, threshold_birads='0')`: Fraction of cases assigned BI-RADS 0 or follow-up required
- `cancer_detection_rate(predictions, ground_truth)`: Cancers detected per 1000 screens
- `ppv_of_recall(recalled_cases, ground_truth)`: Fraction of recalls that were cancers

**Multi-seed aggregation:**
- `aggregate_seeds(results_list)`: Takes a list of metric dictionaries (one per seed), returns mean ± std for every metric

**Prohibited metrics:** Raw accuracy on imbalanced binary tasks must never be reported as a primary metric. Include an assertion: if the positive class prevalence is < 20%, raise a `ValueError` if `accuracy` is requested as the sole metric.

### 9.3 Evaluation Protocol

Implement `src/evaluation/__init__.py` containing `EvaluationProtocol`:

**`run_evaluation(model_name, dataset_name, split='test')` method:**

This method enforces the evaluation protocol:
1. Check if the test set has been evaluated before for this model/dataset combination (using a flag file in `data/`)
2. If yes: raise an error — "Test set has already been evaluated. Re-evaluation would compromise the single-evaluation guarantee."
3. If no: run evaluation, write the flag file, return results

**Evaluation sequence:**
1. Load the test split (patient IDs from `data/splits/{dataset_name}_splits.json`)
2. Run the pipeline on all test cases
3. Compute all metrics
4. Log all metrics to MLflow
5. Save full per-case results to `data/` with timestamp
6. Write the flag file

**Report format:** The evaluation script produces a markdown table of all metrics formatted for easy inclusion in a research paper. Each metric is reported as `mean ± std` across seeds.

### 9.4 Radiologist Evaluation Protocol

Create `docs/radiologist_evaluation_guide.md` and implement `src/evaluation/radiologist_protocol.py`:

**`create_evaluation_batch(test_predictions, n=100)` method:**
- Stratified sample: 20 BI-RADS 1, 15 BI-RADS 2, 15 BI-RADS 3, 15 BI-RADS 4A, 15 BI-RADS 4B, 10 BI-RADS 4C, 10 BI-RADS 5
- Remove all patient identifiers (full de-identification)
- Include: the generated report, the BI-RADS prediction, the uncertainty prediction set, the driving view attribution
- Export to a PDF or standardized format suitable for radiologist review
- Randomize the order

**`compute_radiologist_agreement(ratings_df)` method:**
- Computes Fleiss' kappa across all radiologists for each evaluation dimension
- Flags dimensions where κ < 0.6 as having ambiguous criteria

**Evaluation dimensions and scales** (from Section 5.5 of the paper): implement all five dimensions with their exact scales and minimum acceptable thresholds.

---

## Phase 10: Safety Testing and Clinical Validation

### 10.1 Validation Gate

Before proceeding to Phase 11:

- [ ] All clinical safety tests in `tests/test_clinical_safety.py` pass
- [ ] Contradiction rate is below 5% on the validation set for the best-performing model
- [ ] Under-triage rate for BI-RADS 4C/5 cases is explicitly reported (not suppressed)
- [ ] All dangerous output patterns are caught by the safety checker
- [ ] A `KNOWN_LIMITATIONS.md` file is created documenting all identified limitations

### 10.2 Clinical Safety Test Suite

Implement `tests/test_clinical_safety.py`:

Write tests for every dangerous failure mode identified in the paper:

**Test 1 — Under-triage detection:** Given a BI-RADS 5 ground truth label and a model prediction of BI-RADS 3, verify the under-triage counter increments correctly.

**Test 2 — Hallucination prevention:** Given a DMID single-view image processed with the correct single-view prompt, verify the output does NOT contain references to: "bilateral", "both breasts", "left CC view", "right MLO view" (when only one of these is present).

**Test 3 — BI-RADS 5 routing:** Given softmax probabilities where p(BI-RADS 5) = 0.15, verify the routing is always `urgent_human_review` regardless of other probabilities.

**Test 4 — Contradiction catching:** Given a report where findings = "No abnormalities detected" and BI-RADS = "4C", verify the consistency checker returns `is_consistent = False`.

**Test 5 — Schema enforcement:** Given a malformed JSON with BI-RADS = "6" (invalid), verify Pydantic validation raises a `ValidationError`.

**Test 6 — Data leakage prevention:** Verify that no test-split patient ID appears in the FAISS index by checking the index metadata.

**Test 7 — Single test evaluation:** Verify the flag file mechanism prevents double evaluation.

**Test 8 — Proxy label propagation:** Verify that all outputs derived from proxy BI-RADS 4 subcategory labels contain the `is_proxy_label: True` metadata field.

### 10.3 Known Limitations Document

Create `KNOWN_LIMITATIONS.md` that explicitly documents:

1. **Quality assessor limitation:** Trained on synthetic artifacts; requires validation on real rejected acquisitions before deployment
2. **BI-RADS 4 subcategory labels:** Proxy labels derived from morphological rules, not radiologist adjudication
3. **BI-RADS 5 calibration:** Insufficient sample size (n≈55) for class-conditional conformal calibration; safety rule used instead
4. **DMID label quality:** Parsing from free-text reports introduces noise; see audit CSV for confidence distribution
5. **MammoCLIP availability:** If BiomedCLIP substitution was used, note this here with justification
6. **Human inter-reader agreement ceiling:** Human radiologists achieve κ≈0.45–0.65 for BI-RADS categorization; model performance must be contextualized against this ceiling, not perfect labels
7. **Dataset demographic limitations:** VinDr-Mammo is from Vietnamese patients; DMID is from India; generalization to other populations is not validated
8. **Screening vs. diagnostic:** This system has not been validated in a prospective screening setting; shadow-mode validation is required before deployment

---

## Phase 11: Deployment Infrastructure

### 11.1 Validation Gate

Before proceeding to completion:

- [ ] REST API endpoint accepts a DICOM file and returns a valid `BIMamOutput` JSON
- [ ] Docker Compose brings up all services and the API responds within 60 seconds
- [ ] Deployment guide documents hardware requirements, setup steps, and operational procedures
- [ ] Model cards for all three models are complete
- [ ] MLflow experiment shows at least one complete training run with all metrics logged
- [ ] README.md provides a working quickstart guide

### 11.2 REST API

Create a simple FastAPI application in `src/api.py` that:

- `POST /process`: Accepts a DICOM file (multipart upload) and a JSON body with patient metadata, returns `BIMamOutput` JSON
- `GET /health`: Returns service health status and model availability
- `GET /models`: Returns available models and their current status
- `POST /calibrate`: Admin endpoint to trigger conformal calibration on validation set (requires authentication)

**CRITICAL:** The API must never log or store raw DICOM images or patient identifiers outside the designated `data/` directory. Include a prominent comment in the API code: "PHI PROTECTION: No patient data leaves this server. All processing is local."

### 11.3 Model Cards

Create model cards in `docs/model_cards/` for each of the three models. Each model card must document:
- Base model and fine-tuning dataset
- Training configuration (QLoRA parameters, all hyperparameters)
- Intended use and known limitations
- Evaluation results (all metrics, all seeds, mean ± std)
- Out-of-scope uses
- Ethical considerations
- PHI handling
- Which data splits were used for training, validation, and test

### 11.4 Deployment Guide

Create `docs/deployment_guide.md` documenting:
- Minimum hardware requirements
- Step-by-step setup from scratch
- How to obtain VinDr-Mammo access from PhysioNet
- How to add new datasets
- How to update models
- How to trigger re-calibration after adding new validation data
- Operational monitoring recommendations

---

## Phase 12: Notebooks and Final Validation

### 12.1 Final Validation Checklist

Before marking implementation complete:

- [ ] All 6 notebooks run end-to-end without errors
- [ ] All unit tests pass (`pytest tests/ -v`)
- [ ] Code coverage is ≥80% on `src/` (`pytest --cov=src tests/`)
- [ ] `black` and `isort` format checks pass
- [ ] `mypy` type checks pass with no errors
- [ ] `README.md` quickstart guide works on a clean environment
- [ ] All `KNOWN_LIMITATIONS.md` items are traceable to specific code comments
- [ ] MLflow contains at least: 3 complete training runs, calibration run, evaluation run
- [ ] The complete output schema JSON validates against all 10 BI-RADS classes

### 12.2 Notebooks

Create the following Jupyter notebooks with complete, runnable content:

1. **`01_data_exploration.ipynb`:** Load both datasets, visualize class distributions, show example DICOM images, show pixel spacing statistics, show the split distributions

2. **`02_quality_assessment_validation.ipynb`:** Evaluate the quality assessor on synthetic artifacts, show confusion matrix, show failure cases

3. **`03_rag_retrieval_analysis.ipynb`:** Show retrieval examples for representative queries, visualize embedding space with UMAP, show MMR vs. naive retrieval comparison, demonstrate collapse detection

4. **`04_training_curves.ipynb`:** Plot training/validation loss curves for all 3 models × 3 seeds, show early stopping points, compare convergence across models

5. **`05_conformal_calibration.ipynb`:** Show calibration reliability diagrams for all models, show prediction set size distributions, show coverage per class, demonstrate routing decision distribution

6. **`06_radiologist_results.ipynb`:** Load and visualize radiologist panel results (or show the protocol and example output format if panel is not yet completed), show inter-rater agreement

---

## Implementation Invariants

The following invariants must hold throughout the entire codebase. Violating any of them is a critical error:

**INV-1 (No test leakage):** The test set must not influence any model parameter, threshold, prompt selection, hyperparameter, or calibration parameter. The only operation on the test set is final evaluation, exactly once.

**INV-2 (No suspicion as model output):** The suspicion field must always be derived deterministically from BI-RADS using `derive_suspicion_from_birads`. It must never be predicted by the model or used as a training target.

**INV-3 (No raw accuracy on imbalanced tasks):** Raw accuracy must not appear as a headline metric for any binary finding detection task (mass, calcification, asymmetry). AUPRC is required.

**INV-4 (Proxy label flagging):** All outputs that derive from proxy BI-RADS 4 subcategory labels must carry the `is_proxy_label: True` metadata flag. This flag must not be stripped in any post-processing step.

**INV-5 (Single-view prompt integrity):** When processing DMID single-view images, the four-view prompt must never be used. The `DynamicPromptSelector` must be called for every image, regardless of dataset.

**INV-6 (Dataset calibration isolation):** Conformal prediction thresholds calibrated on VinDr-Mammo must not be applied to DMID predictions, and vice versa.

**INV-7 (PHI locality):** No patient data, image data, or report text is transmitted to any external service. All embeddings, model calls, and storage are local.

**INV-8 (Symmetric fine-tuning):** All three models must be fine-tuned under identical QLoRA configuration, with results averaged across the same set of random seeds. Any comparison between fine-tuned models must reflect only the model difference, not training condition differences.

**INV-9 (BI-RADS 5 safety rule):** If the softmax probability for BI-RADS 5 exceeds 0.1 for any model, the routing must be `urgent_human_review`. This rule takes precedence over all conformal prediction set computations.

**INV-10 (Contradiction rate reporting):** The logical contradiction rate must be reported alongside all performance metrics. It is not optional. Models with contradiction rate > 5% must be flagged as unsafe in their model cards.

---

## Known External Dependencies and Fallbacks

Document and handle the following cases where expected resources may not be available:

| Resource | Primary | Fallback | Handling |
|----------|---------|----------|---------|
| MammoCLIP weights | HuggingFace | BiomedCLIP | Document substitution in model card and all tables |
| llava-med:7b in Ollama | Official registry | Custom Modelfile from HuggingFace | Document in setup script |
| VinDr-Mammo | PhysioNet (credentialed) | None (dataset required) | Exit with instructions |
| GPU with 16GB VRAM | NVIDIA GPU | CPU (slow but functional) | Log warning, proceed |
| Outlines library | pip install outlines | Regex JSON extraction + Pydantic | Log which path was taken |

---

## Completion Criteria

The implementation is complete when:

1. All 12 phase validation gates pass
2. All 10 implementation invariants are verified by unit tests
3. A complete end-to-end run (data → training → evaluation) completes without errors
4. All known limitations are documented
5. The repository can be cloned on a clean machine and the quickstart guide works
6. At least one complete MLflow experiment exists showing training, calibration, and evaluation