#!/usr/bin/env bash
# Preprocess datasets: generate splits, derive BI-RADS 4 subcategories, audit DMID labels
# Run this after datasets are downloaded.

set -euo pipefail

PYTHON="python"

echo "=========================================="
echo "BI-Mam Data Preprocessing Pipeline"
echo "=========================================="

# Step 1: Generate patient-level stratified splits
# NOTE: This requires patient_id → label mapping to be extracted from dataset metadata first.
# For now, this script is a placeholder that documents the expected workflow.

echo ""
echo "Step 1: Generate dataset splits (placeholder)"
echo "In practice, run:"
echo "  python -m src.data.splitter --dataset vindr_mammo --labels-file data/raw/vindr_mammo/labels.csv"
echo "  python -m src.data.splitter --dataset dmid --labels-file data/raw/dmid/labels.csv"

echo ""
echo "Step 2: Derive BI-RADS 4 subcategories (placeholder)"
echo "In practice, run:"
echo "  python -m src.data.birads4_deriver --input data/raw/vindr_mammo/labels.csv --output data/audits/birads4_uncertain_cases.csv"

echo ""
echo "Step 3: Audit DMID labels (placeholder)"
echo "In practice, run:"
echo "  python -m src.data.label_auditor --input data/raw/dmid/reports.csv --output data/audits/dmid_label_audit.csv"

echo ""
echo "Preprocessing complete (all steps documented as placeholders — implement per dataset metadata)."
