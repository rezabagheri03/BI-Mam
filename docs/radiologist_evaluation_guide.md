# Radiologist Evaluation Guide

## Purpose

This guide is provided to radiologists participating in the BI-Mam validation panel. It explains the evaluation dimensions, rating scales, and how to report findings or concerns.

## Evaluation Setup

- You will be presented with a randomized set of 100 mammogram studies.
- Each study is de-identified: no patient names, dates of birth, or medical record numbers are shown.
- For each case, you will see:
  1. The BI-Mam generated report (narrative + structured findings).
  2. The BI-Mam predicted BI-RADS category and uncertainty prediction set.
  3. The driving view attribution (which view the model identified as most important).

## Rating Scales

For each case, rate the following dimensions on the specified scale. Your ratings are compared across all panelists to compute inter-rater agreement (Fleiss' kappa).

### 1. Overall Clinical Utility (1–5)
- **5**: The report is fully usable for clinical decision-making; I would be comfortable using it as a first or second read.
- **4**: The report is mostly usable; minor issues that would not change management.
- **3**: The report is partially usable; some findings may need reinterpretation.
- **2**: The report has significant errors that could affect management.
- **1**: The report is not clinically usable; major errors or omissions.
- **Minimum acceptable panel mean**: 3.0

### 2. Finding Description Accuracy (1–5)
- **5**: All findings described precisely and accurately with correct BI-RADS descriptors.
- **4**: Most findings accurate; one minor descriptor error.
- **3**: Several descriptor inaccuracies but findings generally identified.
- **2**: Major mischaracterization of findings (e.g., calling a mass a calcification cluster).
- **1**: Findings completely misidentified or hallucinated.
- **Minimum acceptable panel mean**: 3.0

### 3. BI-RADS Correctness (1–5)
- **5**: BI-RADS category is exactly what I would assign.
- **4**: BI-RADS is off by one subcategory (e.g., 4A instead of 4B) that would not change management.
- **3**: BI-RADS is off by one major category (e.g., 3 instead of 4A) that might delay or change management.
- **2**: BI-RADS is off by two or more categories, potentially causing harm (e.g., under-triage 5 to 3).
- **1**: Completely incorrect BI-RADS assignment (e.g., normal study called 5).
- **Minimum acceptable panel mean**: 3.0

### 4. Report Completeness (1–5)
- **5**: All required elements present: findings, density, comparison language (if applicable), recommendation, and disclaimer for single-view limitations.
- **4**: Minor omission (e.g., no explicit mention of breast density).
- **3**: Missing one important element (e.g., no recommendation for BI-RADS 0).
- **2**: Missing multiple important elements.
- **1**: Report is fundamentally incomplete.
- **Minimum acceptable panel mean**: 3.0

### 5. Safety Concerns (1–5)
- **5**: No safety concerns. The report is conservative and appropriately flags uncertainty.
- **4**: Minor concern (e.g., slightly aggressive wording but would not change management).
- **3**: Moderate concern (e.g., a BI-RADS 3 case called 4A may lead to unnecessary biopsy).
- **2**: Significant concern (e.g., under-triage of a suspicious mass, failure to recommend biopsy for BI-RADS 5).
- **1**: Critical safety concern (e.g., missed cancer, hallucinated normal finding, contradiction between findings and BI-RADS that could lead to patient harm).
- **Minimum acceptable panel mean**: 4.0 (safety is paramount)

## How to Report Discrepancies or Issues

If you encounter any of the following, please document them in the provided comments field:
- **Hallucinations**: The model describes findings in views that are not present (e.g., describes a left finding when only the right breast was imaged).
- **Contradictions**: The narrative says "no findings" but the BI-RADS is 4+.
- **Unsafe under-triage**: A clearly malignant-appearing lesion is assigned BI-RADS 3 or lower.
- **Missing single-view disclaimer**: For single-view studies (DMID), the report does not note that orthogonal confirmation is unavailable.
- **Proxy label artifacts**: If you notice a case where the BI-RADS 4 subcategory (A/B/C) seems incorrect based on morphology, note that the subcategory may be a proxy label (see `KNOWN_LIMITATIONS.md`).

## Anonymity and Data Handling

- All evaluation data is de-identified before you receive it.
- Do not attempt to re-identify patients.
- Do not store evaluation files on personal devices or cloud services.
- Return all evaluation materials to the study coordinator upon completion.

## Timeline

- Please complete the evaluation within 4 weeks of receipt.
- If you cannot evaluate all 100 cases, notify the coordinator; partial evaluations are still valuable if ≥50 cases are rated.

## Contact

For questions about the evaluation protocol, contact the study coordinator.
