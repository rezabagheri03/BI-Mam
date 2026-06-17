#!/usr/bin/env bash
# Generate radiologist evaluation batch and export for panel review
# Stratified sample: 100 cases across BI-RADS categories

set -euo pipefail

PYTHON="python"
OUTPUT_DIR="data/radiologist_evaluation"
mkdir -p "${OUTPUT_DIR}"

echo "=========================================="
echo "BI-Mam Radiologist Evaluation Protocol"
echo "=========================================="

echo ""
echo "Stratification plan (100 cases):"
echo "  - 20 BI-RADS 1"
echo "  - 15 BI-RADS 2"
echo "  - 15 BI-RADS 3"
echo "  - 15 BI-RADS 4A"
echo "  - 15 BI-RADS 4B"
echo "  - 10 BI-RADS 4C"
echo "  - 10 BI-RADS 5"
echo ""

# Placeholder: actual implementation would:
# 1. Load test predictions from evaluation output
# 2. Stratified sample according to plan
# 3. De-identify all patient data
# 4. Randomize order
# 5. Export to PDF/CSV for radiologist panel

echo "NOTE: This is a placeholder script. Implement src.evaluation.radiologist_protocol.create_evaluation_batch() for actual execution."
echo ""

# In practice:
#   python -m src.evaluation.radiologist_protocol \
#       --predictions data/vindr_mammo_test_predictions.json \
#       --output ${OUTPUT_DIR}/radiologist_batch_$(date +%Y%m%d).csv

echo "Radiologist evaluation batch export placeholder complete."
