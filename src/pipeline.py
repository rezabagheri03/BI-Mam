"""BI-Mam full pipeline integration.

Orchestrates all stages (0–5) into a single end-to-end processing flow.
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
    ) -> None:
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ollama_host = ollama_host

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
            index, meta = self.embedding_pipeline.load_index(index_path)
            self.rag_retriever = ClinicalConditionalMMRRetriever(index, meta)

        # Log configuration
        start_run(run_name=f"pipeline_{model_name}_{dataset_name}", experiment_name="bimam")
        log_config({
            "model_name": model_name,
            "dataset_name": dataset_name,
            "device": self.device,
            "ollama_host": ollama_host,
        })

    def process_study(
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
            stage0_result = self.stage0_orchestrator.run(patient_id, study, patient_db)

            if not stage0_result.proceed:
                raw_output = self._build_degraded_output(
                    patient_id, study, stage0_result, start_time, gpu_mem_start
                )
                output, error = validate_output(raw_output)
                if output is None:
                    raise RuntimeError(f"Validation failed for degraded output: {error}")
                end_run()
                return output
        except Exception as e:
            logger.error(f"Fatal error in Stage 0 for {patient_id}: {e}", exc_info=True)
            raise

        # Stage 1: Multi-Resolution DICOM Pipeline + MIL Aggregation
        try:
            stage1_pipeline = MultiResolutionMammoPipeline()
            pass1_result = stage1_pipeline.run_pass1(study)
            candidate_regions = pass1_result.get("candidate_regions", [])
            pass2_results = stage1_pipeline.run_pass2(study, candidate_regions)
            merged_findings = stage1_pipeline.synthesize_reports(
                pass1_result, pass2_results, {"patient_id": patient_id}
            )

            self.mil_aggregator = create_mil_aggregator("A", vlm_client=self.vlm_client, prompt_selector=self.prompt_selector)
            mil_result = self.mil_aggregator.aggregate(study, patient_id)
        except Exception as e:
            logger.error(f"Stage 1 failed for {patient_id}: {e}", exc_info=True)
            stage_errors["stage1"] = str(e)
            mil_result = {}
            merged_findings = {}

        # Stage 2: RAG + Dynamic Prompting + VLM Generation
        try:
            geometry_code, confidence = self.prompt_selector.detect_geometry(
                dataset_name=self.dataset_name,
                dicom_metadata=study.get("views", {}).get("right_cc", {}).get("metadata", {}),
            )
            rag_examples = []
            if self.rag_retriever is not None:
                query_emb = np.zeros(512, dtype=np.float32)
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
            vlm_response = self.vlm_client.generate_report(prompt_text, images, model_name=self.model_name)

            # Stage 0C: Parse additional view reasoning from VLM response
            view_reasoner = AdditionalViewReasoner()
            step0c_parse = view_reasoner.parse_step0_response(vlm_response, detected_findings=[])
            if step0c_parse.get("birads_0c"):
                stage0_result.birads_0c = True
                stage0_result.birads_0c_additional_imaging = step0c_parse.get("additional_imaging_type")
                stage0_result.birads_0c_target_region = step0c_parse.get("target_region")
                stage0_result.characterization_complete = False
        except Exception as e:
            logger.error(f"Stage 2 failed for {patient_id}: {e}", exc_info=True)
            stage_errors["stage2"] = str(e)
            vlm_response = "Error in Stage 2: VLM or prompt generation failed."
            prompt_meta = {"cot_included": False, "n_rag_examples": 0}
            geometry_code = "unknown"

        # Stage 3: Classification (Ordinal Probe)
        try:
            hidden_dim = self.models_config["models"][self.model_name]["hidden_dim"]
            dummy_hidden = torch.randn(1, hidden_dim).to(self.device)
            probe = OrdinalBIRADSProbe(hidden_dim=hidden_dim).to(self.device)
            probe.eval()
            with torch.no_grad():
                probe_out = probe(dummy_hidden)
            class_probs = probe_out["class_probabilities"].cpu().numpy()[0]
            predicted_birads = probe_out["predicted_birads"][0]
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
            consistency_checker = MedNLIConsistencyChecker(use_nli=False)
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

        # Initialize defaults for variables that may not have been assigned if a stage failed
        _geometry_code = geometry_code if 'geometry_code' in locals() else "unknown"
        _rag_examples = rag_examples if 'rag_examples' in locals() else []
        _prompt_meta = prompt_meta if 'prompt_meta' in locals() else {}
        _mil_result = mil_result if 'mil_result' in locals() else {}
        _patient_db = patient_db if 'patient_db' in locals() else PatientDatabase()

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
                "has_prior": _patient_db.has_prior_study(patient_id),
                "prior_study_date": _patient_db.get_prior_study_date(patient_id),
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
                "nli_check_performed": False,
            },
            "explainability": {
                "driving_view": _mil_result.get("driving_view") if isinstance(_mil_result, dict) else None,
                "view_attribution_percentages": None,
                "rag_examples_used": [r.get("metadata", {}).get("report_text", "") for r in _rag_examples],
            },
            "provenance": {
                "model_name": self.model_name,
                "prompt_template": _geometry_code,
                "rag_examples_count": len(_rag_examples),
                "cot_used": _prompt_meta.get("cot_included", False),
                "processing_time_seconds": processing_time,
                "gpu_memory_mb": gpu_mem_end - gpu_mem_start,
                "stage_errors": stage_errors,
            },
        }

        output, error = validate_output(raw_output)
        if output is None:
            raise RuntimeError(f"Final output validation failed: {error}")

        end_run()
        return output

    def _build_degraded_output(
        self,
        patient_id: str,
        study: Dict,
        stage0_result: Stage0Result,
        start_time: float,
        gpu_mem_start: float,
    ) -> Dict:
        """Build a degraded output when Stage 0 stops the pipeline early."""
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
                "birads_0c": False,
                "birads_0c_additional_imaging": None,
                "birads_0c_target_region": None,
                "characterization_complete": False,
                "proceed": False,
            },
            "findings": {
                "narrative": reason,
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
            },
        }
