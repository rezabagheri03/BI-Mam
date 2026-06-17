#!/usr/bin/env bash
# Setup Ollama and pull required models for BI-Mam
# Logs model versions to configs/ollama_model_versions.txt for reproducibility pinning

set -euo pipefail

OLLAMA_VERSIONS_FILE="configs/ollama_model_versions.txt"
mkdir -p configs

# 1. Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "Ollama not found. Installing..."
    curl -fsSL https://ollama.com/install.sh | sh
fi

# 2. Start Ollama service if not running
if ! pgrep -x "ollama" > /dev/null; then
    echo "Starting Ollama service..."
    ollama serve &
    sleep 5
fi

# 3. Pull models
MODELS=(
    "medgemma:4b"
    "llava-med:7b"
    "qwen2.5-vl:7b"
)

for MODEL in "${MODELS[@]}"; do
    echo "Pulling model: ${MODEL}"
    if ollama pull "${MODEL}"; then
        echo "Successfully pulled ${MODEL}"
    else
        echo "WARNING: Failed to pull ${MODEL}. Attempting fallback..."
        if [ "${MODEL}" == "llava-med:7b" ]; then
            echo "LLaVA-Med fallback: configs/Modelfile_llava_med is provided for manual import."
            echo "Steps to import:"
            echo "  1. Download or convert microsoft/llava-med-7b weights to GGUF format."
            echo "  2. Update the 'FROM' path in configs/Modelfile_llava_med to point to the GGUF file."
            echo "  3. Run: ollama create llava-med:7b -f configs/Modelfile_llava_med"
        fi
    fi
done

# 4. Verify each model with a test prompt
rm -f "${OLLAMA_VERSIONS_FILE}"
echo "BI-Mam Ollama Model Versions" > "${OLLAMA_VERSIONS_FILE}"
echo "Generated: $(date -u +"%Y-%m-%dT%H:%M:%SZ")" >> "${OLLAMA_VERSIONS_FILE}"
echo "" >> "${OLLAMA_VERSIONS_FILE}"

for MODEL in "${MODELS[@]}"; do
    echo "Verifying ${MODEL}..."
    RESPONSE=$(ollama run "${MODEL}" "Hello. Respond with a single word." 2>/dev/null || echo "FAILED")
    if [ "${RESPONSE}" == "FAILED" ]; then
        echo "WARNING: ${MODEL} did not respond to test prompt."
    else
        echo "${MODEL}: OK" >> "${OLLAMA_VERSIONS_FILE}"
        # Try to get version info (best effort)
        ollama show "${MODEL}" 2>/dev/null >> "${OLLAMA_VERSIONS_FILE}" || echo "${MODEL}: version info unavailable" >> "${OLLAMA_VERSIONS_FILE}"
    fi
    echo "" >> "${OLLAMA_VERSIONS_FILE}"
done

echo "Ollama setup complete. Model versions logged to ${OLLAMA_VERSIONS_FILE}"
