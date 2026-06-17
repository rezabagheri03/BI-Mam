#!/usr/bin/env bash
# Build FAISS RAG index from training split embeddings
# Run this after preprocessing and before training/evaluation.

set -euo pipefail

PYTHON="python"

echo "=========================================="
echo "BI-Mam RAG Index Builder"
echo "=========================================="

# Placeholder script: actual implementation would load training split images/reports,
# compute multimodal embeddings with MammoCLIP/BiomedCLIP, and build FAISS indices.

# In practice, run:
#   python -m src.stage2.embeddings --dataset vindr_mammo --split train --output data/embeddings/vindr_mammo_index/
#   python -m src.stage2.embeddings --dataset dmid --split train --output data/embeddings/dmid_index/

echo ""
echo "NOTE: This is a placeholder script. The RAG index building requires:"
echo "  1. Training split data loaded from data/splits/{dataset}_splits.json"
echo "  2. MammoCLIP (or BiomedCLIP fallback) embeddings for each case"
echo "  3. FAISS index construction (IndexFlatL2 or IndexIVFFlat)"
echo "  4. Metadata CSV mapping index positions to patient IDs, BI-RADS labels, and reports"
echo ""

echo "Checking training splits..."
for DATASET in vindr_mammo dmid; do
    SPLIT_FILE="data/splits/${DATASET}_splits.json"
    if [ -f "${SPLIT_FILE}" ]; then
        echo "  ${DATASET}: split file found."
    else
        echo "  ${DATASET}: split file NOT found. Run preprocess_data.sh first."
    fi
done

echo ""
echo "RAG index build placeholder complete. Implement Python module for actual embedding/index generation."
