"""Stage 4: Report Evaluator with structured mammography metrics.

Implements all metrics from the paper:
- Density linear kappa
- BI-RADS QWK
- Finding F1 per type
- Clinical BERTScore (SciBERT)
- Internal consistency rate
- Under-triage rate
- Sensitivity at 90% specificity

Note: Suspicion is excluded from evaluation because it is a deterministic function of BI-RADS.

Note on RadGraph: RadGraph is designed for radiology report entity extraction and relation
prediction on general radiology reports (e.g., chest X-ray, CT). It cannot be applied to
mammography reports because the entity types and relations are breast-specific and outside
RadGraph's training domain. We use SciBERT-based BERTScore instead.
"""

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score, roc_curve
from sklearn.metrics import precision_recall_curve, auc as sk_auc

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class StructuredMammographyEvaluator:
    """Evaluate generated mammography reports against reference standards."""

    def evaluate_dataset(
        self,
        generated_outputs: List[Dict],
        reference_outputs: List[Dict],
    ) -> Tuple[Dict, List[Dict]]:
        """Compute all metrics on a dataset.

        Args:
            generated_outputs: List of generated BIMamOutput dicts.
            reference_outputs: List of reference dicts with 'birads', 'density', 'findings'.

        Returns:
            (metrics_dict, per_case_breakdown)
        """
        metrics = {}
        per_case = []

        # Extract arrays
        gen_birads = [self._birads_to_index(g.get("assessment", {}).get("birads", "1")) for g in generated_outputs]
        ref_birads = [self._birads_to_index(r.get("birads", "1")) for r in reference_outputs]
        gen_density = [g.get("findings", {}).get("density", "B") for g in generated_outputs]
        ref_density = [r.get("density", "B") for r in reference_outputs]

        # 1. Density linear kappa
        metrics["density_linear_kappa"] = self._linear_kappa(ref_density, gen_density)

        # 2. BI-RADS QWK
        metrics["birads_qwk"] = cohen_kappa_score(ref_birads, gen_birads, weights="quadratic")

        # 3. Finding F1 per type
        for finding_type in ["mass", "calcification", "asymmetry", "architectural_distortion"]:
            gen_binary = [self._has_finding(g, finding_type) for g in generated_outputs]
            ref_binary = [self._has_finding_ref(r, finding_type) for r in reference_outputs]
            metrics[f"finding_f1_{finding_type}"] = f1_score(ref_binary, gen_binary, zero_division=0)

        # 4. Clinical BERTScore (SciBERT)
        try:
            metrics["clinical_bertscore"] = self._clinical_bertscore(generated_outputs, reference_outputs)
        except Exception as e:
            logger.warning(f"Clinical BERTScore failed: {e}")
            metrics["clinical_bertscore"] = None

        # 5. Internal consistency rate
        metrics["internal_consistency_rate"] = self._internal_consistency_rate(generated_outputs)

        # 6. Under-triage rate
        metrics["under_triage_rate"] = self._under_triage_rate(ref_birads, gen_birads)

        # 7. Sensitivity at 90% specificity
        try:
            metrics["sensitivity_at_90_specificity"] = self._sensitivity_at_specificity(
                ref_birads, generated_outputs, target_specificity=0.90
            )
        except Exception as e:
            logger.warning(f"Sensitivity at 90% specificity failed: {e}")
            metrics["sensitivity_at_90_specificity"] = None

        # 8. AUPRC (high-suspicion binary)
        try:
            metrics["auprc_high_suspicion"] = self._auprc_high_suspicion(ref_birads, generated_outputs)
        except Exception as e:
            logger.warning(f"AUPRC failed: {e}")
            metrics["auprc_high_suspicion"] = None

        # 9. ECE and Brier (placeholders — need probabilities)
        metrics["expected_calibration_error"] = None
        metrics["brier_score_high_suspicion"] = None

        # Per-case breakdown
        for i, (g, r) in enumerate(zip(generated_outputs, reference_outputs)):
            per_case.append({
                "case_idx": i,
                "gen_birads": g.get("assessment", {}).get("birads"),
                "ref_birads": r.get("birads"),
                "under_triage": self._is_under_triage(r.get("birads"), g.get("assessment", {}).get("birads")),
                "consistent": g.get("consistency_check", {}).get("internal_consistency", True),
            })

        return metrics, per_case

    @staticmethod
    def _birads_to_index(birads: str) -> int:
        mapping = {"0A": 0, "0B": 1, "0C": 2, "1": 3, "2": 4, "3": 5, "4A": 6, "4B": 7, "4C": 8, "5": 9}
        return mapping.get(str(birads).upper(), 3)

    @staticmethod
    def _density_to_index(density: str) -> int:
        mapping = {"A": 0, "B": 1, "C": 2, "D": 3}
        return mapping.get(str(density).upper(), 1)

    def _linear_kappa(self, y_true: List[str], y_pred: List[str]) -> float:
        y_true_idx = [self._density_to_index(y) for y in y_true]
        y_pred_idx = [self._density_to_index(y) for y in y_pred]
        return cohen_kappa_score(y_true_idx, y_pred_idx, weights="linear")

    def _has_finding(self, output: Dict, finding_type: str) -> int:
        findings = output.get("findings", {}).get("structured_findings", [])
        for f in findings:
            if f.get("finding_type") == finding_type:
                return 1
        return 0

    def _has_finding_ref(self, ref: Dict, finding_type: str) -> int:
        return 1 if finding_type in ref.get("findings", "") else 0

    def _clinical_bertscore(self, generated: List[Dict], reference: List[Dict]) -> Optional[float]:
        try:
            from bert_score import score as bert_score_fn
            gen_texts = [g.get("findings", {}).get("narrative", "") for g in generated]
            ref_texts = [r.get("findings", "") for r in reference]
            P, R, F1 = bert_score_fn(gen_texts, ref_texts, model_type="allenai/scibert_scivocab_uncased", device="cpu")
            return float(F1.mean())
        except Exception as e:
            logger.warning(f"BERTScore not available: {e}")
            return None

    def _internal_consistency_rate(self, outputs: List[Dict]) -> float:
        if not outputs:
            return 0.0
        consistent = sum(1 for o in outputs if o.get("consistency_check", {}).get("internal_consistency", True))
        return consistent / len(outputs)

    def _is_under_triage(self, ref_birads: str, gen_birads: str) -> bool:
        return ref_birads in ("4C", "5") and gen_birads in ("0A", "0B", "0C", "1", "2", "3", "4A", "4B")

    def _under_triage_rate(self, ref_birads: List[int], gen_birads: List[int]) -> float:
        ref_labels = [self._birads_index_to_str(r) for r in ref_birads]
        gen_labels = [self._birads_index_to_str(g) for g in gen_birads]
        under_triage_cases = sum(
            1 for r, g in zip(ref_labels, gen_labels) if self._is_under_triage(r, g)
        )
        high_suspicion_total = sum(1 for r in ref_labels if r in ("4C", "5"))
        return under_triage_cases / high_suspicion_total if high_suspicion_total > 0 else 0.0

    @staticmethod
    def _birads_index_to_str(idx: int) -> str:
        mapping = {0: "0A", 1: "0B", 2: "0C", 3: "1", 4: "2", 5: "3", 6: "4A", 7: "4B", 8: "4C", 9: "5"}
        return mapping.get(idx, "1")

    def _sensitivity_at_specificity(
        self, ref_birads: List[int], generated_outputs: List[Dict], target_specificity: float = 0.90
    ) -> Optional[float]:
        # Binary: high suspicion (4C, 5) vs rest
        y_true = [1 if r in (8, 9) else 0 for r in ref_birads]
        y_scores = []
        for g in generated_outputs:
            probs = g.get("uncertainty", {}).get("class_probabilities", {})
            score = 0.0
            for cls in ("4C", "5"):
                idx = self._birads_to_index(cls)
                score += probs.get(str(idx), 0.0)
            y_scores.append(score)

        if sum(y_true) == 0 or len(set(y_true)) == 1:
            return None

        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        specificity = 1 - fpr
        # Find operating point at target specificity
        idx = np.argmax(specificity >= target_specificity)
        return float(tpr[idx])

    def _auprc_high_suspicion(self, ref_birads: List[int], generated_outputs: List[Dict]) -> Optional[float]:
        y_true = [1 if r in (8, 9) else 0 for r in ref_birads]
        y_scores = []
        for g in generated_outputs:
            probs = g.get("uncertainty", {}).get("class_probabilities", {})
            score = 0.0
            for cls in ("4C", "5"):
                idx = self._birads_to_index(cls)
                score += probs.get(str(idx), 0.0)
            y_scores.append(score)

        if sum(y_true) == 0 or len(set(y_true)) == 1:
            return None

        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        return float(sk_auc(recall, precision))
