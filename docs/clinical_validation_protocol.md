# Clinical Validation Protocol for BI-Mam

## Overview

This document defines the clinical validation protocol required before BI-Mam can be deployed in any clinical setting. All listed phases must be completed with documented results.

## Phase 1: Technical Validation

1. **DICOM Compatibility**
   - Load and process 100+ DICOM files from each target modality (digital mammography, tomosynthesis if supported).
   - Verify pixel spacing extraction, photometric interpretation handling, and window leveling.

2. **Pipeline Robustness**
   - Run end-to-end processing on 50+ complete studies (4-view) and 50+ incomplete studies (1-2 views).
   - Verify no unhandled exceptions and all outputs validate against `BIMamOutput` schema.

3. **Performance Benchmarks**
   - Measure end-to-end latency per study on target hardware (16GB VRAM GPU).
   - Target: <60 seconds per 4-view study (including VLM inference, RAG retrieval, and classification).

## Phase 2: Quantitative Performance Validation

1. **Classification Metrics**
   - Quadratic Weighted Kappa (QWK) on test set (reported per model × seed).
   - Under-triage rate for true BI-RADS 4C/5 cases (must be explicitly reported, not suppressed).
   - Sensitivity at 90% specificity for high-suspicion binary task.

2. **Safety Metrics**
   - Logical contradiction rate must be <5% on validation set for the best-performing model.
   - Internal consistency rate (fraction of outputs passing `MedNLIConsistencyChecker`).

3. **Calibration Metrics**
   - Expected Calibration Error (ECE) and Brier score on validation set.
   - Reliability diagram generation and review.

4. **Conformal Prediction**
   - Empirical coverage must be ≥90% for reliable classes (≥200 calibration samples).
   - BI-RADS 5 safety rule must trigger correctly in all synthetic and real test cases where p(5) > 0.1.

## Phase 3: Radiologist Panel Evaluation

1. **Panel Composition**
   - Minimum 3 board-certified radiologists with mammography expertise.
   - Stratified sample: 100 cases distributed across all BI-RADS categories (per paper specification).
   - Full de-identification of all patient data before panel review.

2. **Evaluation Dimensions**
   - Overall clinical utility (1–5 scale, min acceptable = 3.0).
   - Finding description accuracy (1–5, min = 3.0).
   - BI-RADS correctness (1–5, min = 3.0).
   - Report completeness (1–5, min = 3.0).
   - Safety concerns (1–5, min = 4.0).

3. **Inter-Rater Agreement**
   - Compute Fleiss' kappa per dimension.
   - Flag any dimension with κ < 0.6 as having ambiguous criteria; refine evaluation protocol and re-test.

## Phase 4: Shadow-Mode Validation

1. **Prospective Study**
   - Run BI-Mam in shadow mode (parallel to standard care, no influence on clinical decisions) for a minimum of 1,000 screening mammograms or 3 months, whichever is longer.

2. **Screening Metrics**
   - Recall rate: target 5–12%.
   - Cancer detection rate (CDR): target ≥5 per 1,000 screens.
   - Positive predictive value (PPV) of recalled cases.

3. **Discrepancy Analysis**
   - For every case where BI-Mam and the radiologist disagree, perform a third-read adjudication by a senior radiologist.
   - Document reasons for discrepancies (e.g., false positive VLM hallucination, missed subtle finding, BI-RADS category boundary disagreement).

## Phase 5: Regulatory and Ethical Review

1. **IRB Approval**
   - All validation involving real patient data must have IRB approval and informed consent where required.

2. **Bias and Fairness Audit**
   - Evaluate performance stratified by age, breast density, and body habitus if demographic data is available.
   - Document any subgroup disparities in the model cards and deployment guide.

3. **Limitation Documentation**
   - All limitations from `KNOWN_LIMITATIONS.md` must be reviewed and confirmed as still accurate.
   - Update limitations based on validation findings.

## Completion Criteria

Clinical validation is complete when:
- All Phase 1–5 steps are documented with signed-off results.
- The contradiction rate is <5% on the validation set.
- The under-triage rate is explicitly reported and clinically justified.
- The radiologist panel has rated the system as acceptable on all dimensions.
- Shadow-mode screening metrics are within acceptable ranges.
- IRB and regulatory documentation is complete.
