#!/usr/bin/env bash
# setup.sh — create environment and install dependencies for BPPs
# Usage:
#   ./setup.sh               # uses environment.yml and env name BPPs
#   ./setup.sh myenv.yml FooEnv  # use custom env file and name

set -euo pipefail

ENV_FILE="${1:-environment.yml}"
ENV_NAME="${2:-BPPs}"
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.8.2}"
PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"

echo "Using env file: $ENV_FILE"
echo "Environment name: $ENV_NAME"

# Check for conda
if ! command -v conda &>/dev/null; then
  echo "ERROR: conda not found. Please install Anaconda/Miniconda and ensure 'conda' is on PATH."
  exit 1
fi

# Ensure conda works in non-interactive shell
CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# Create or update the environment
if conda env list | awk '{print $1}' | grep -q "^${ENV_NAME}$"; then
  echo "Conda environment '${ENV_NAME}' exists — updating from ${ENV_FILE} (if applicable)..."
  conda env update -n "${ENV_NAME}" -f "${ENV_FILE}" || true
else
  echo "Creating conda environment '${ENV_NAME}' from ${ENV_FILE}..."
  conda env create -f "${ENV_FILE}" -n "${ENV_NAME}"
fi

echo "Activating environment: ${ENV_NAME}"
conda activate "${ENV_NAME}"

echo "Installing PyTorch + torchvision + torchaudio (specified versions)..."
# Use the user's command exactly (keeps CUDA wheel index)
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url "${PYTORCH_INDEX_URL}"

echo "Installing flash-attn==${FLASH_ATTN_VERSION} from prebuilt wheel (no compile)..."
# Compiling flash-attn from source needs a full CUDA toolkit and ~15 min; instead
# install the prebuilt wheel matching this env: torch 2.5 / cu12 / cp312 / abiFALSE
# (matches torch==2.5.1+cu124 + python 3.12 pinned above). If you bump torch or
# python, update the wheel tag accordingly — see github.com/Dao-AILab/flash-attention/releases
FLASH_ATTN_WHEEL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/flash_attn-${FLASH_ATTN_VERSION}+cu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
python -m pip install "${FLASH_ATTN_WHEEL}"

echo "Installing project in editable mode (pip install -e .). Make sure you're in the repository root where setup.py or pyproject.toml exists."
python -m pip install -e .

echo "Checkpoints and benchmarks are not downloaded by this script: place them in ./ckpt and ./benchmarks."

echo "Setup complete. To enter the environment in this shell: run 'conda activate ${ENV_NAME}'"
