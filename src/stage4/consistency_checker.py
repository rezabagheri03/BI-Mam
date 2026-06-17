"""Stage 4: MedNLI Consistency Checker.

Checks for logical contradictions between findings narrative and BI-RADS assessment.
Uses fast rule-based checks first, then lightweight NLI for ambiguous cases.
"""

from typing import Dict, Optional, Tuple

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class MedNLIConsistencyChecker:
    """Check consistency between findings, BI-RADS, and suspicion level."""

    # NLI model ID (lightweight cross-encoder)
    NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-small"

    def __init__(self, use_nli: bool = True) -> None:
        self.use_nli = use_nli
        self._nli_model = None
        self._nli_tokenizer = None

    def _load_nli(self) -> None:
        if self._nli_model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self._nli_tokenizer = AutoTokenizer.from_pretrained(self.NLI_MODEL_ID)
        self._nli_model = AutoModelForSequenceClassification.from_pretrained(self.NLI_MODEL_ID)
        self._nli_model.eval()

    def _nli_entailment(self, premise: str, hypothesis: str) -> str:
        """Run NLI and return 'ENTAILMENT', 'NEUTRAL', or 'CONTRADICTION'."""
        self._load_nli()
        inputs = self._nli_tokenizer(
            premise, hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        import torch
        with torch.no_grad():
            logits = self._nli_model(**inputs).logits
        probs = logits.softmax(dim=1)
        # Typical order: contradiction, entailment, neutral
        labels = ["CONTRADICTION", "ENTAILMENT", "NEUTRAL"]
        return labels[probs.argmax(dim=1).item()]

    def _birads_to_hypothesis(self, birads: str) -> str:
        """Convert BI-RADS to a clinical hypothesis string for NLI."""
        hypotheses = {
            "0A": "This mammogram has technical inadequacy and requires repeat imaging.",
            "0B": "This mammogram requires comparison with prior studies.",
            "0C": "This mammogram is incomplete and requires additional views.",
            "1": "This mammogram is normal with no abnormalities.",
            "2": "This mammogram shows benign findings with no suspicion.",
            "3": "This mammogram shows probably benign findings requiring short-term follow-up.",
            "4A": "This mammogram shows low suspicion findings with malignancy probability between 2 and 10 percent.",
            "4B": "This mammogram shows intermediate suspicion findings with malignancy probability between 10 and 50 percent.",
            "4C": "This mammogram shows high suspicion findings with malignancy probability between 50 and 95 percent.",
            "5": "This mammogram is highly suggestive of malignancy with probability greater than 95 percent.",
        }
        return hypotheses.get(birads, f"This mammogram is classified as BI-RADS {birads}.")

    def check_consistency(self, findings: str, birads: str, suspicion: str) -> Tuple[bool, Optional[str]]:
        """Check for contradictions.

        Returns:
            (is_consistent, contradiction_type)
            contradiction_type is one of:
                'RULE_NORMAL_HIGH_BIRADS', 'RULE_BIRADS_SUSPICION_MISMATCH',
                'RULE_ZERO_NOT_INCOMPLETE', 'NLI_CONTRADICTION', 'NONE'
        """
        findings_lower = findings.lower()
        suspicion_lower = suspicion.lower()

        # Rule 1: No findings / normal + high BI-RADS
        if any(kw in findings_lower for kw in ["no findings", "normal", "unremarkable", "no abnormality"]):
            if birads in ("4A", "4B", "4C", "5"):
                return False, "RULE_NORMAL_HIGH_BIRADS"

        # Rule 2: Healthy / unremarkable + BI-RADS 4 or 5
        if any(kw in findings_lower for kw in ["healthy", "unremarkable"]):
            if birads in ("4", "4A", "4B", "4C", "5"):
                return False, "RULE_BIRADS_SUSPICION_MISMATCH"

        # Rule 3: Suspicion healthy + high BI-RADS
        if suspicion_lower == "healthy" and birads in ("4A", "4B", "4C", "5"):
            return False, "RULE_BIRADS_SUSPICION_MISMATCH"

        # Rule 4: Suspicion suspicious + BI-RADS 1 or 2
        if suspicion_lower in ("suspicious", "highly_suspicious") and birads in ("1", "2"):
            return False, "RULE_BIRADS_SUSPICION_MISMATCH"

        # Rule 5: BI-RADS 5 without biopsy / highly suspicious mention
        if birads == "5" and "biopsy" not in findings_lower and "highly suspicious" not in findings_lower:
            return False, "RULE_BIRADS_SUSPICION_MISMATCH"

        # Rule 6: BI-RADS 0A/B/C + suspicion not incomplete
        if birads in ("0A", "0B", "0C") and suspicion_lower != "incomplete":
            return False, "RULE_ZERO_NOT_INCOMPLETE"

        # NLI check for ambiguous cases (if enabled and rules pass)
        if self.use_nli:
            hypothesis = self._birads_to_hypothesis(birads)
            nli_result = self._nli_entailment(findings, hypothesis)
            if nli_result == "CONTRADICTION":
                return False, "NLI_CONTRADICTION"

        return True, "NONE"

    def compute_contradiction_rate(self, outputs: list) -> float:
        """Compute logical contradiction rate across a list of outputs.

        Each output is a dict with keys: 'findings', 'birads', 'suspicion'.
        """
        if not outputs:
            return 0.0
        contradictions = 0
        for out in outputs:
            consistent, ctype = self.check_consistency(
                out.get("findings", ""),
                out.get("birads", ""),
                out.get("suspicion", ""),
            )
            if not consistent:
                contradictions += 1
        return contradictions / len(outputs)
