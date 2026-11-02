#!/usr/bin/env python3
"""Cross-platform Ollama setup script for BI-Mam.

Works on Windows, Linux, and macOS. Downloads models, verifies them, and logs versions.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

MODELS = ["medgemma:4b", "llava-med:7b", "qwen2.5-vl:7b"]
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
VERSIONS_FILE = Path("configs/ollama_model_versions.txt")


def ollama_installed() -> bool:
    try:
        subprocess.run(["ollama", "--version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def start_ollama() -> bool:
    try:
        # Check if already running
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        if r.status_code == 200:
            return True
    except Exception:
        pass

    print("Starting Ollama server...")
    try:
        if sys.platform == "win32":
            # On Windows, start Ollama app or use 'ollama serve' in background
            subprocess.Popen(["ollama", "serve"], creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(5)
        # Verify
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
        return r.status_code == 200
    except Exception as e:
        print(f"Failed to start Ollama: {e}")
        return False


def pull_model(model: str) -> bool:
    print(f"Pulling {model}...")
    try:
        result = subprocess.run(
            ["ollama", "pull", model],
            capture_output=True,
            text=True,
            timeout=1800,  # 30 min timeout for large models
        )
        if result.returncode == 0:
            return True
        print(f"Pull failed: {result.stderr}")
        return False
    except subprocess.TimeoutExpired:
        print(f"Pull timed out for {model}")
        return False
    except Exception as e:
        print(f"Pull error: {e}")
        return False


def verify_model(model: str) -> bool:
    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": model, "prompt": "Hello. Respond with a single word.", "stream": False},
            timeout=60,
        )
        if r.status_code == 200:
            return True
        return False
    except Exception as e:
        print(f"Verification request failed: {e}")
        return False


def create_llava_med_modelfile():
    modelfile = Path("configs/Modelfile_llava_med")
    if not modelfile.exists():
        print(f"Modelfile not found at {modelfile}")
        return False
    print("Creating llava-med:7b from custom Modelfile...")
    try:
        # On Windows, we need to copy a dummy GGUF or use a different approach
        # since llama.cpp conversion is complex. For now, warn the user.
        print("WARNING: llava-med:7b requires manual conversion from HuggingFace to GGUF.")
        print("Steps:")
        print("  1. Download microsoft/llava-med-7b from HuggingFace")
        print("  2. Convert to GGUF using llama.cpp or similar tools")
        print("  3. Update 'FROM' path in configs/Modelfile_llava_med")
        print("  4. Run: ollama create llava-med:7b -f configs/Modelfile_llava_med")
        return False
    except Exception as e:
        print(f"Modelfile creation failed: {e}")
        return False


def main():
    global OLLAMA_HOST
    parser = argparse.ArgumentParser(description="Setup Ollama for BI-Mam")
    parser.add_argument("--host", default=OLLAMA_HOST, help="Ollama host URL")
    args = parser.parse_args()

    OLLAMA_HOST = args.host.rstrip("/")

    if not ollama_installed():
        print("ERROR: Ollama is not installed or not in PATH.")
        print("Download from: https://ollama.com/download")
        sys.exit(1)

    if not start_ollama():
        print("ERROR: Could not start or connect to Ollama server.")
        print("Please start Ollama manually and re-run this script.")
        sys.exit(1)

    results = {}
    for model in MODELS:
        if not pull_model(model):
            if model == "llava-med:7b":
                create_llava_med_modelfile()
            results[model] = "FAILED"
            continue

        if verify_model(model):
            results[model] = "OK"
        else:
            results[model] = "VERIFY_FAILED"

    # Write versions file
    VERSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(VERSIONS_FILE, "w") as f:
        f.write("BI-Mam Ollama Model Versions\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n\n")
        for model, status in results.items():
            f.write(f"{model}: {status}\n\n")

    print(f"\nSetup complete. Results written to {VERSIONS_FILE}")
    for model, status in results.items():
        print(f"  {model}: {status}")


if __name__ == "__main__":
    main()
