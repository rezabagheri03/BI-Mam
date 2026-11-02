"""DMID label auditing from free-text reports.

Parses BI-RADS categories, density categories, and finding types from free-text.
Generates an audit CSV with confidence flags for every parsing decision.
"""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ParsedLabel:
    raw_text_span: str
    parsed_value: str
    confidence: str  # HIGH, MEDIUM, LOW


@dataclass
class DMIDAuditRow:
    case_id: str
    birads: ParsedLabel
    density: ParsedLabel
    findings: List[ParsedLabel] = field(default_factory=list)
    report_text: str = ""


class DMIDLabelAuditor:
    """Parse and audit DMID free-text report labels."""

    # BI-RADS regex patterns (case-insensitive)
    # Order matters: more specific patterns (4A, 4B, 4C) before generic (4)
    BIRADS_PATTERNS = [
        (r"BI-RADS\s*[:\-]?\s*4\s*A\b", "4A", "HIGH"),
        (r"BI-RADS\s*[:\-]?\s*4\s*B\b", "4B", "HIGH"),
        (r"BI-RADS\s*[:\-]?\s*4\s*C\b", "4C", "HIGH"),
        (r"BI-RADS\s*[:\-]?\s*4\b", "4", "HIGH"),
        (r"BI-RADS\s*[:\-]?\s*0\b", "0", "HIGH"),
        (r"BI-RADS\s*[:\-]?\s*1\b", "1", "HIGH"),
        (r"BI-RADS\s*[:\-]?\s*2\b", "2", "HIGH"),
        (r"BI-RADS\s*[:\-]?\s*3\b", "3", "HIGH"),
        (r"BI-RADS\s*[:\-]?\s*5\b", "5", "HIGH"),
        (r"category\s*4\s*A", "4A", "MEDIUM"),
        (r"category\s*4\s*B", "4B", "MEDIUM"),
        (r"category\s*4\s*C", "4C", "MEDIUM"),
        (r"category\s*4", "4", "MEDIUM"),
        (r"category\s*0", "0", "MEDIUM"),
        (r"category\s*1", "1", "MEDIUM"),
        (r"category\s*2", "2", "MEDIUM"),
        (r"category\s*3", "3", "MEDIUM"),
        (r"category\s*5", "5", "MEDIUM"),
        (r"\bBIRADS\s*4A\b", "4A", "MEDIUM"),
        (r"\bBIRADS\s*4B\b", "4B", "MEDIUM"),
        (r"\bBIRADS\s*4C\b", "4C", "MEDIUM"),
        (r"\bBIRADS\s*4\b", "4", "MEDIUM"),
        (r"\bBIRADS\s*0\b", "0", "MEDIUM"),
        (r"\bBIRADS\s*1\b", "1", "MEDIUM"),
        (r"\bBIRADS\s*2\b", "2", "MEDIUM"),
        (r"\bBIRADS\s*3\b", "3", "MEDIUM"),
        (r"\bBIRADS\s*5\b", "5", "MEDIUM"),
    ]

    # Density patterns
    DENSITY_PATTERNS = [
        (r"density\s*[:\-]?\s*A\b", "A", "HIGH"),
        (r"density\s*[:\-]?\s*B\b", "B", "HIGH"),
        (r"density\s*[:\-]?\s*C\b", "C", "HIGH"),
        (r"density\s*[:\-]?\s*D\b", "D", "HIGH"),
        (r"\bfatty\b", "A", "MEDIUM"),
        (r"\bscattered\b", "B", "MEDIUM"),
        (r"\bheterogeneous\s*density\b", "C", "MEDIUM"),
        (r"\bdense\b", "D", "MEDIUM"),
    ]

    # Finding type patterns
    FINDING_PATTERNS = [
        (r"\bmass\b", "mass", "HIGH"),
        (r"\bcalcification\b", "calcification", "HIGH"),
        (r"\bmicrocalcification\b", "calcification", "HIGH"),
        (r"\basymmetr\w+", "asymmetry", "MEDIUM"),
        (r"\barchitectural\s*distortion\b", "architectural_distortion", "HIGH"),
    ]

    def parse_birads(self, text: str) -> Optional[ParsedLabel]:
        """Parse BI-RADS category from free-text report."""
        text_lower = text.lower()
        for pattern, value, confidence in self.BIRADS_PATTERNS:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                return ParsedLabel(
                    raw_text_span=match.group(0),
                    parsed_value=value,
                    confidence=confidence,
                )
        return ParsedLabel(raw_text_span="", parsed_value="UNKNOWN", confidence="LOW")

    def parse_density(self, text: str) -> Optional[ParsedLabel]:
        """Parse density category from free-text report."""
        text_lower = text.lower()
        for pattern, value, confidence in self.DENSITY_PATTERNS:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                return ParsedLabel(
                    raw_text_span=match.group(0),
                    parsed_value=value,
                    confidence=confidence,
                )
        return ParsedLabel(raw_text_span="", parsed_value="UNKNOWN", confidence="LOW")

    def parse_findings(self, text: str) -> List[ParsedLabel]:
        """Parse finding types from free-text report."""
        text_lower = text.lower()
        findings = []
        for pattern, value, confidence in self.FINDING_PATTERNS:
            for match in re.finditer(pattern, text_lower, re.IGNORECASE):
                findings.append(
                    ParsedLabel(
                        raw_text_span=match.group(0),
                        parsed_value=value,
                        confidence=confidence,
                    )
                )
        if not findings:
            findings.append(ParsedLabel(raw_text_span="", parsed_value="none", confidence="LOW"))
        return findings

    def audit_case(self, case_id: str, report_text: str) -> DMIDAuditRow:
        """Audit a single DMID case."""
        return DMIDAuditRow(
            case_id=case_id,
            birads=self.parse_birads(report_text),
            density=self.parse_density(report_text),
            findings=self.parse_findings(report_text),
            report_text=report_text,
        )

    def audit_all(
        self, cases: List[Tuple[str, str]], output_path: Optional[Path] = None
    ) -> List[DMIDAuditRow]:
        """Audit all DMID cases and optionally write to CSV.

        Args:
            cases: List of (case_id, report_text) tuples.
            output_path: Path to write audit CSV.

        Returns:
            List of DMIDAuditRow objects.
        """
        results = []
        confidence_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "FAILURE": 0}

        for case_id, report_text in cases:
            row = self.audit_case(case_id, report_text)
            results.append(row)

            for label in [row.birads, row.density] + row.findings:
                confidence_counts[label.confidence] = confidence_counts.get(label.confidence, 0) + 1

            if row.birads.parsed_value == "UNKNOWN":
                confidence_counts["FAILURE"] += 1

        total = len(results)
        low_count = confidence_counts.get("LOW", 0)
        low_pct = (low_count / total) * 100 if total > 0 else 0

        logger.info(
            f"DMID audit: HIGH={confidence_counts['HIGH']}, "
            f"MEDIUM={confidence_counts['MEDIUM']}, LOW={confidence_counts['LOW']}, "
            f"FAILURE={confidence_counts['FAILURE']}"
        )
        if low_pct > 15:
            logger.warning(
                f"WARNING: {low_pct:.1f}% of DMID cases have LOW confidence parses. "
                "DMID results should be treated with caution."
            )
            raise RuntimeError(
                f"DMID governance block: {low_pct:.1f}% of cases have LOW confidence parses "
                f"(threshold: 15%). Evaluation on DMID is blocked until the label audit is reviewed. "
                f"Review {output_path} for the full audit. "
                f"To override (not recommended), set DMID_AUDIT_STRICT=false in .env."
            )

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "case_id",
                        "birads_value",
                        "birads_confidence",
                        "birads_span",
                        "density_value",
                        "density_confidence",
                        "density_span",
                        "findings",
                        "report_text",
                    ]
                )
                for row in results:
                    findings_str = "; ".join(
                        [f"{f.parsed_value}({f.confidence})" for f in row.findings]
                    )
                    writer.writerow(
                        [
                            row.case_id,
                            row.birads.parsed_value,
                            row.birads.confidence,
                            row.birads.raw_text_span,
                            row.density.parsed_value,
                            row.density.confidence,
                            row.density.raw_text_span,
                            findings_str,
                            row.report_text[:500],  # truncated for CSV readability
                        ]
                    )
            logger.info(f"Wrote DMID audit CSV to {output_path}")

        return results
