#!/usr/bin/env bash
# Run full evaluation on test set for all models and datasets
# Enforces single-evaluation guarantee (flag file mechanism)

set -euo pipefail

PYTHON="python"

echo "=========================================="
echo "BI-Mam Evaluation Pipeline"
echo "=========================================="

# Check prerequisites
if ! curl -s http://localhost:5000 >/dev/null 2>&1; then
    echo "WARNING: MLflow server not detected at localhost:5000. Metrics may not be logged."
fi

echo ""
echo "Evaluation protocol:"
echo "  1. For each model × dataset, verify test set has NOT been previously evaluated."
echo "  2. If already evaluated, ABORT with error (single-evaluation guarantee, INV-1)."
echo "  3. Run end-to-end pipeline on all test cases."
echo "  4. Compute all metrics (QWK, under-triage, sensitivity@90spec, AUPRC, ECE, Brier, density kappa, finding F1, BERTScore, internal consistency)."
echo "  5. Log to MLflow. Save per-case results. Write flag file."
echo "  6. Report mean ± std across seeds."
echo ""

# Placeholder evaluation workflow
for DATASET in vindr_mammo dmid; do
    for MODEL in medgemma_4b llava_med_7b qwen25_vl_7b; do
        FLAG_FILE="data/evaluated_${DATASET}_${MODEL}.flag"
        if [ -f "${FLAG_FILE}" ]; then
            echo "  [SKIP] ${MODEL} on ${DATASET}: already evaluated (flag file exists)."
            echo "         To force re-evaluation, delete ${FLAG_FILE}. THIS IS STRONGLY DISCOURAGED."
            continue
        fi
        echo "  [PLANNED] Evaluating ${MODEL} on ${DATASET} test set."
        echo "            Flag file after evaluation: ${FLAG_FILE}"
    done
done

echo ""
echo "NOTE: This is a placeholder script. Implement src.evaluation.EvaluationProtocol.run_evaluation() for actual execution."
