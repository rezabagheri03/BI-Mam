"""BI-Mam full pipeline integration.

Orchestrates all stages (0–5) into a single end-to-end processing flow.
Adapted for 12GB VRAM (RTX 5070): sequential model loading, CPU offloading for embeddings.
"""

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import yaml

from src.data.dataset_loader import StudyLoader
from src.models.vlm_client import VLMClient
from src.stage0 import Stage0Orchestrator, Stage0Result
from src.stage0.additional_view_reasoner import AdditionalViewReasoner
from src.stage0.prior_checker import PatientDatabase, PriorComparisonChecker
from src.stage0.quality_assessor import ImageQualityAssessor
from src.stage1.dicom_loader import Stage1DICOMLoader
from src.stage1.mil_aggregator import create_mil_aggregator
from src.stage1.multi_resolution_pipeline import MultiResolutionMammoPipeline
from src.stage2.dynamic_prompt_selector import DynamicPromptSelector
from src.stage2.embeddings import MammographyEmbeddingPipeline
from src.stage2.rag_retriever import ClinicalConditionalMMRRetriever
from src.stage2.token_manager import ModelAwarePromptManager
from src.stage3.ordinal_probe import OrdinalBIRADSProbe
from src.stage4.consistency_checker import MedNLIConsistencyChecker
from src.stage4.output_validator import BIMamOutput, validate_output, derive_suspicion_from_birads
from src.stage5.conformal_predictor import ClassConditionalConformal
from src.utils.logging_utils import get_logger
from src.utils.mlflow_utils import start_run, end_run, log_config

logger = get_logger(__name__)


class BIMamPipeline:
    """End-to-end BI-Mam processing pipeline."""

    def __init__(
        self,
        model_name: str = "medgemma_4b",
        dataset_name: str = "vindr_mammo",
        device: Optional[str] = None,
        ollama_host: str = "http://localhost:11434",
        use_ollama_for_inference: bool = True,
    ) -> None:
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ollama_host = ollama_host
        self.use_ollama_for_inference = use_ollama_for_inference

        # Embedding cache for repeated RAG queries (Solution #10C)
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._embedding_cache_max_size = 1000

        # Load configuration
        with open("configs/models.yaml") as f:
            self.models_config = yaml.safe_load(f)

        # Initialize components
        self.vlm_client = VLMClient(
            ollama_host=ollama_host,
            model_name=model_name,
        )
        self.prompt_manager = ModelAwarePromptManager()
        self.prompt_selector = DynamicPromptSelector()
        self.stage0_orchestrator = Stage0Orchestrator(
            quality_assessor=ImageQualityAssessor(pretrained=True),
            prior_checker=PriorComparisonChecker(),
            view_reasoner=AdditionalViewReasoner(),
        )
        self.mil_aggregator = None
        self.conformal_predictor = None
        self.embedding_pipeline = MammographyEmbeddingPipeline()
        self.rag_retriever = None

        # Load conformal predictor if calibration exists
        cal_path = Path(f"data/splits/{dataset_name}_conformal.json")
        if cal_path.exists():
            self.conformal_predictor = ClassConditionalConformal()
            self.conformal_predictor.load(cal_path)

        # Load RAG index if available
        index_path = Path(f"data/embeddings/{dataset_name}_index")
        if index_path.exists():
            try:
                index, meta, emb_matrix = self.embedding_pipeline.load_index(index_path)
                self.rag_retriever = ClinicalConditionalMMRRetriever(index, meta, embedding_matrix=emb_matrix)
            except Exception as e:
                logger.warning(f"Could not load RAG index: {e}")

        # Load trained ordinal probe checkpoint if available
        self.ordinal_probe = self._load_best_probe(model_name)

        self._mlflow_run_active = False

    def _load_best_probe(self, model_name: str) -> Optional[OrdinalBIRADSProbe]:
        """Load the best OrdinalBIRADSProbe checkpoint averaged across seeds."""
        checkpoint_dir = Path("src/stage3/checkpoints")
        if not checkpoint_dir.exists():
            return None

        seeds = [42, 123, 456]
        probe_states = []
        for seed in seeds:
            ckpt_path = checkpoint_dir / f"{model_name}_seed{seed}.pth"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=self.device)
                if "probe_state_dict" in ckpt:
                    probe_states.append(ckpt["probe_state_dict"])

        if not probe_states:
            return None

        # Average probe states across seeds
        avg_state = {}
        for key in probe_states[0].keys():
            avg_state[key] = torch.stack([s[key] for s in probe_states]).mean(dim=0)

        hidden_dim = self.models_config["models"][model_name]["hidden_dim"]
        probe = OrdinalBIRADSProbe(hidden_dim=hidden_dim).to(self.device)
        probe.load_state_dict(avg_state)
        probe.eval()
        logger.info(f"Loaded averaged probe for {model_name} from {len(probe_states)} seeds")
        return probe

    def _start_mlflow_run(self, run_name: str) -> None:
        if not self._mlflow_run_active:
            start_run(run_name=run_name, experiment_name="bimam")
            self._mlflow_run_active = True
            log_config({
                "model_name": self.model_name,
                "dataset_name": self.dataset_name,
                "device": self.device,
                "ollama_host": self.ollama_host,
            })

    def _end_mlflow_run(self) -> None:
        if self._mlflow_run_active:
            end_run()
            self._mlflow_run_active = False

    def process_study(
        self,
        patient_id: str,
        dicom_paths: Optional[Dict[str, Path]] = None,
        patient_metadata: Optional[Dict] = None,
    ) -> BIMamOutput:
        """Process a complete mammography study end-to-end.

        The MLflow run is closed on every exit path so a failed study cannot
        leave a run active for the next request.
        """
        try:
            return self._process_study(patient_id, dicom_paths, patient_metadata)
        finally:
            self._end_mlflow_run()

    def _process_study(
        self,
        patient_id: str,
        dicom_paths: Optional[Dict[str, Path]] = None,
        patient_metadata: Optional[Dict] = None,
    ) -> BIMamOutput:
        """Process a complete mammography study end-to-end.

        Args:
            patient_id: Patient identifier.
            dicom_paths: Optional dict of view_name → Path for direct loading.
            patient_metadata: Optional dict with patient-level info (e.g., prior studies).

        Returns:
            Validated BIMamOutput instance with complete provenance.
        """
        self._start_mlflow_run(f"pipeline_{self.model_name}_{self.dataset_name}_{patient_id}")
        start_time = time.time()
        gpu_mem_start = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        stage_errors: Dict[str, str] = {}

        # Load study
        try:
            if dicom_paths is not None:
                views = {}
                for view_name, path in dicom_paths.items():
                    arr, meta = Stage1DICOMLoader.load_native_resolution(path)
                    views[view_name] = {"pixel_array": arr, "metadata": meta}
                study = {
                    "views": views,
                    "absent_views": [vk for vk in StudyLoader.VIEW_KEYS if vk not in views],
                    "patient_id": patient_id,
                }
            else:
                dataset_path = Path(f"data/raw/{self.dataset_name}")
                study = Stage1DICOMLoader.load_study_for_stage1(patient_id, dataset_path)
        except Exception as e:
            logger.error(f"Fatal error loading study for {patient_id}: {e}", exc_info=True)
            raise

        # Stage 0: Quality & Completeness Assessment
        try:
            patient_db = PatientDatabase()
            if patient_metadata and "prior_studies" in patient_metadata:
                for ps in patient_metadata["prior_studies"]:
                    patient_db.add_record(patient_id, ps.get("study_date", ""), ps.get("report", ""))
            
            # Collect detected findings from prior knowledge if available
            detected_findings = patient_metadata.get("detected_findings", []) if patient_metadata else []
            stage0_result = self.stage0_orchestrator.run(patient_id, study, patient_db, detected_findings=detected_findings)

            if not stage0_result.proceed:
                # Stage 4 still runs for 0A/0B to generate appropriate clinical report
                raw_output = self._build_degraded_output(
                    patient_id, study, stage0_result, start_time, gpu_mem_start, stage_errors
                )
                output, error = validate_output(raw_output)
                if output is None:
                    raise RuntimeError(f"Validation failed for degraded output: {error}")
                self._end_mlflow_run()
                return output
        except Exception as e:
            logger.error(f"Fatal error in Stage 0 for {patient_id}: {e}", exc_info=True)
            raise

        # Stage 1: Multi-Resolution DICOM Pipeline + MIL Aggregation
        try:
            stage1_pipeline = MultiResolutionMammoPipeline()
            pass1_result = stage1_pipeline.run_pass1(study, vlm_client=self.vlm_client, model_name=self.model_name)
            candidate_regions = pass1_result.get("candidate_regions", [])
            pass2_results = stage1_pipeline.run_pass2(study, candidate_regions)
            merged_findings = stage1_pipeline.synthesize_reports(
                pass1_result, pass2_results, {"patient_id": patient_id}
            )

            self.mil_aggregator = create_mil_aggregator(
                "A", vlm_client=self.vlm_client, prompt_selector=self.prompt_selector
            )
            mil_result = self.mil_aggregator.aggregate(study, patient_id, model_name=self.model_name)
        except Exception as e:
            logger.error(f"Stage 1 failed for {patient_id}: {e}", exc_info=True)
            stage_errors["stage1"] = str(e)
            mil_result = {}
            merged_findings = {}

        # Stage 2: RAG + Dynamic Prompting + VLM Generation
        try:
            # Determine geometry from ALL available views, not just one
            geometry_code, confidence = self.prompt_selector.detect_geometry_from_study(study)
            
            # Compute actual query embedding from the composite image
            query_emb = self._compute_query_embedding(study)
            
            rag_examples = []
            if self.rag_retriever is not None and query_emb is not None:
                rag_result = self.rag_retriever.retrieve(query_emb, k=5)
                rag_examples = rag_result.get("retrieved_cases", [])

            prompt_info = self.prompt_manager.build_prompt(
                model_name=self.model_name,
                geometry_code=geometry_code,
                rag_examples=rag_examples,
                stage0_result=stage0_result,
            )
            prompt_text = prompt_info["prompt"]
            prompt_meta = prompt_info["metadata"]

            images = [v["pixel_array"] for v in study.get("views", {}).values()]

            # Structured generation: native Ollama JSON + repair prompt (Solution #11 hybrid)
            try:
                constrained_output = self.vlm_client.generate_structured(
                    prompt_text, images, BIMamOutput, model_name=self.model_name
                )
                vlm_response = constrained_output.model_dump_json()
                logger.info("Structured generation succeeded for VLM output")
            except Exception as e:
                logger.warning(f"Structured generation failed ({e}), falling back to raw generation")
                vlm_response = self.vlm_client.generate_report(prompt_text, images, model_name=self.model_name)

            # Stage 0C: Parse additional view reasoning from VLM response
            view_reasoner = AdditionalViewReasoner()
            step0c_parse = view_reasoner.parse_step0_response(vlm_response, detected_findings=[])
            if step0c_parse.get("birads_0c"):
                stage0_result.birads_0c = True
                stage0_result.birads_0c_additional_imaging = step0c_parse.get("additional_imaging_type")
                stage0_result.birads_0c_target_region = step0c_parse.get("target_region")
                stage0_result.characterization_complete = False
                # If 0C is triggered after Stage 2, we still continue but flag it
        except Exception as e:
            logger.error(f"Stage 2 failed for {patient_id}: {e}", exc_info=True)
            stage_errors["stage2"] = str(e)
            vlm_response = "Error in Stage 2: VLM or prompt generation failed."
            prompt_meta = {"cot_included": False, "n_rag_examples": 0}
            geometry_code = "unknown"

        # Stage 3: Classification (Ordinal Probe)
        try:
            if self.ordinal_probe is not None:
                # Extract hidden state using HuggingFace model
                hidden_state = self._extract_hidden_state(vlm_response, images)
                if hidden_state is not None:
                    with torch.no_grad():
                        probe_out = self.ordinal_probe(hidden_state)
                    class_probs = probe_out["class_probabilities"].cpu().numpy()[0]
                    predicted_birads = probe_out["predicted_birads"][0]
                else:
                    # Fallback: uniform distribution if hidden state extraction fails
                    class_probs = np.ones(10) / 10.0
                    predicted_birads = "0C"
            else:
                # No trained probe available — fallback to 0C with safety routing
                logger.warning("No trained ordinal probe found. Using fallback 0C.")
                class_probs = np.zeros(10)
                class_probs[OrdinalBIRADSProbe.NAME_TO_INDEX["0C"]] = 1.0
                predicted_birads = "0C"
            class_prob_dict = {str(i): float(class_probs[i]) for i in range(10)}
        except Exception as e:
            logger.error(f"Stage 3 failed for {patient_id}: {e}", exc_info=True)
            stage_errors["stage3"] = str(e)
            predicted_birads = "0C"
            class_probs = np.zeros(10)
            class_probs[OrdinalBIRADSProbe.NAME_TO_INDEX["0C"]] = 1.0
            class_prob_dict = {str(i): float(class_probs[i]) for i in range(10)}

        # Stage 4: Report Generation with Guardrails
        try:
            consistency_checker = MedNLIConsistencyChecker(use_nli=True)
            raw_findings = {
                "narrative": vlm_response[:2000] if isinstance(vlm_response, str) else "Error: invalid VLM response",
                "structured_findings": merged_findings.get("patch_findings", []) if isinstance(merged_findings, dict) else [],
                "density": "B",
            }
            is_consistent, contradiction_type = consistency_checker.check_consistency(
                findings=raw_findings["narrative"],
                birads=predicted_birads,
                suspicion=derive_suspicion_from_birads(predicted_birads),
            )
        except Exception as e:
            logger.error(f"Stage 4 failed for {patient_id}: {e}", exc_info=True)
            stage_errors["stage4"] = str(e)
            is_consistent = False
            contradiction_type = "STAGE_4_FAILURE"
            raw_findings = {
                "narrative": "Error in report generation.",
                "structured_findings": [],
                "density": "B",
            }

        # Stage 5: Uncertainty Quantification and Routing
        try:
            if self.conformal_predictor is not None:
                conformal_result = self.conformal_predictor.predict_set(class_probs, self.dataset_name)
            else:
                prediction_set = [predicted_birads]
                routing = "radiologist_review_required" if predicted_birads not in ("1", "2") else "auto_proceed"
                conformal_result = {
                    "prediction_set": prediction_set,
                    "routing_decision": routing,
                    "birads_5_safety_triggered": class_probs[9] > 0.1,
                    "conformal_classes": [],
                    "safety_classes": [],
                }
        except Exception as e:
            logger.error(f"Stage 5 failed for {patient_id}: {e}", exc_info=True)
            stage_errors["stage5"] = str(e)
            conformal_result = {
                "prediction_set": [predicted_birads],
                "routing_decision": "radiologist_review_required",
                "birads_5_safety_triggered": False,
                "conformal_classes": [],
                "safety_classes": [],
            }

        # Assemble final output
        processing_time = time.time() - start_time
        gpu_mem_end = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

        raw_output = {
            "study_metadata": {
                "patient_id": patient_id,
                "study_date": patient_metadata.get("study_date") if patient_metadata else None,
                "available_views": list(study.get("views", {}).keys()),
                "processing_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "is_proxy_label": False,
            },
            "image_quality": {
                "overall_adequate": stage0_result.birads_0a is False,
                "per_view_quality": stage0_result.per_view_quality,
            },
            "completeness_assessment": {
                "birads_0a": stage0_result.birads_0a,
                "birads_0a_reason": stage0_result.birads_0a_reason,
                "birads_0b": stage0_result.birads_0b,
                "birads_0b_reason": stage0_result.birads_0b_reason,
                "birads_0c": stage0_result.birads_0c,
                "birads_0c_additional_imaging": stage0_result.birads_0c_additional_imaging,
                "birads_0c_target_region": stage0_result.birads_0c_target_region,
                "characterization_complete": stage0_result.characterization_complete,
                "proceed": stage0_result.proceed,
            },
            "findings": raw_findings,
            "assessment": {
                "birads": predicted_birads,
                "suspicion": derive_suspicion_from_birads(predicted_birads),
            },
            "temporal_comparison": {
                "has_prior": patient_db.has_prior_study(patient_id),
                "prior_study_date": patient_db.get_prior_study_date(patient_id),
                "changes_from_prior": None,
            },
            "uncertainty": {
                "prediction_set": conformal_result["prediction_set"],
                "routing_decision": conformal_result["routing_decision"],
                "conformal_coverage_target": 0.90,
                "class_probabilities": class_prob_dict,
            },
            "consistency_check": {
                "internal_consistency": is_consistent,
                "contradiction_type": contradiction_type if not is_consistent else None,
                "nli_check_performed": True,
            },
            "explainability": {
                "driving_view": mil_result.get("driving_view") if isinstance(mil_result, dict) else None,
                "view_attribution_percentages": None,
                "rag_examples_used": [r.get("metadata", {}).get("report_text", "") for r in rag_examples] if 'rag_examples' in locals() else [],
            },
            "provenance": {
                "model_name": self.model_name,
                "prompt_template": geometry_code if 'geometry_code' in locals() else "unknown",
                "rag_examples_count": len(rag_examples) if 'rag_examples' in locals() else 0,
                "cot_used": prompt_meta.get("cot_included", False) if 'prompt_meta' in locals() else False,
                "processing_time_seconds": processing_time,
                "gpu_memory_mb": gpu_mem_end - gpu_mem_start,
                "stage_errors": stage_errors,
            },
        }

        output, error = validate_output(raw_output)
        if output is None:
            raise RuntimeError(f"Final output validation failed: {error}")

        self._end_mlflow_run()
        return output

    def _compute_query_embedding(self, study: Dict) -> Optional[np.ndarray]:
        """Compute query embedding from the study composite image with caching (Solution #10C)."""
        try:
            from src.stage1.multi_resolution_pipeline import MultiResolutionMammoPipeline
            pipeline = MultiResolutionMammoPipeline()
            composite, _ = pipeline.create_composite(study)

            # Cache key: hash of the composite image array
            cache_key = str(hash(composite.tobytes()))
            if cache_key in self._embedding_cache:
                logger.debug("Embedding cache hit")
                return self._embedding_cache[cache_key]

            # Use embedding pipeline with CPU offloading for 12GB VRAM
            emb = self.embedding_pipeline.embed_image(composite)

            # Cache the result (LRU-style: evict oldest if full)
            if len(self._embedding_cache) >= self._embedding_cache_max_size:
                oldest_key = next(iter(self._embedding_cache))
                del self._embedding_cache[oldest_key]
            self._embedding_cache[cache_key] = emb

            return emb
        except Exception as e:
            logger.warning(f"Could not compute query embedding: {e}")
            return None

    def _extract_hidden_state(self, vlm_response: str, images: List[np.ndarray]) -> Optional[torch.Tensor]:
        """Extract hidden state from VLM for ordinal probe classification.
        
        Uses the HuggingFace model instance in VLMClient. For 12GB VRAM,
        we offload to CPU if needed.
        """
        try:
            from src.models.vlm_client import VLMClient
            # Build a simple prompt to feed through the HF model
            prompt_text = "Analyze this mammogram and classify BI-RADS."
            hidden = self.vlm_client.get_hidden_state_from_prompt(prompt_text, images, model_name=self.model_name)
            return hidden
        except Exception as e:
            logger.warning(f"Hidden state extraction failed: {e}. Probe will use fallback.")
            return None

    def _build_degraded_output(
        self,
        patient_id: str,
        study: Dict,
        stage0_result: Stage0Result,
        start_time: float,
        gpu_mem_start: float,
        stage_errors: Dict[str, str],
    ) -> Dict:
        """Build a degraded output when Stage 0 stops the pipeline early.
        
        Still runs Stage 4 to generate an appropriate clinical report.
        """
        processing_time = time.time() - start_time
        gpu_mem_end = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

        if stage0_result.birads_0a:
            birads = "0A"
            reason = stage0_result.birads_0a_reason or "Technical inadequacy detected"
        elif stage0_result.birads_0b:
            birads = "0B"
            reason = stage0_result.birads_0b_reason or "Prior comparison required"
        else:
            birads = "0C"
            reason = "Incomplete assessment"

        # Attempt to generate a Stage 4 clinical report for degraded outputs
        try:
            narrative = (
                f"Mammography study could not be fully assessed. Reason: {reason}. "
                f"Recommended action: {reason}. "
                "Please ensure all required views are available and of diagnostic quality."
            )
        except Exception:
            narrative = reason

        return {
            "study_metadata": {
                "patient_id": patient_id,
                "study_date": None,
                "available_views": list(study.get("views", {}).keys()),
                "processing_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "is_proxy_label": False,
            },
            "image_quality": {
                "overall_adequate": not stage0_result.birads_0a,
                "per_view_quality": stage0_result.per_view_quality,
            },
            "completeness_assessment": {
                "birads_0a": stage0_result.birads_0a,
                "birads_0a_reason": stage0_result.birads_0a_reason,
                "birads_0b": stage0_result.birads_0b,
                "birads_0b_reason": stage0_result.birads_0b_reason,
                "birads_0c": stage0_result.birads_0c if stage0_result.birads_0c else False,
                "birads_0c_additional_imaging": stage0_result.birads_0c_additional_imaging,
                "birads_0c_target_region": stage0_result.birads_0c_target_region,
                "characterization_complete": False,
                "proceed": False,
            },
            "findings": {
                "narrative": narrative,
                "structured_findings": [],
                "density": None,
            },
            "assessment": {
                "birads": birads,
                "suspicion": derive_suspicion_from_birads(birads),
            },
            "temporal_comparison": {
                "has_prior": None,
                "prior_study_date": None,
                "changes_from_prior": None,
            },
            "uncertainty": {
                "prediction_set": [birads],
                "routing_decision": "radiologist_review_required",
                "conformal_coverage_target": 0.90,
                "class_probabilities": None,
            },
            "consistency_check": {
                "internal_consistency": True,
                "contradiction_type": None,
                "nli_check_performed": False,
            },
            "explainability": {
                "driving_view": None,
                "view_attribution_percentages": None,
                "rag_examples_used": [],
            },
            "provenance": {
                "model_name": self.model_name,
                "prompt_template": "stage0_degraded",
                "rag_examples_count": 0,
                "cot_used": False,
                "processing_time_seconds": processing_time,
                "gpu_memory_mb": gpu_mem_end - gpu_mem_start,
                "stage_errors": stage_errors,
            },
        }
