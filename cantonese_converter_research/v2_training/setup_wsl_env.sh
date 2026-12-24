#!/usr/bin/env bash
set -euo pipefail

# Dedicated WSL ROCm 7.2.1 Python 3.12 environment for Cantonese V2 SFT & ONNX/GGUF export
VENV_DIR="/home/mick/venvs/cantonese-v2-rocm"
TORCH_WHL="/home/mick/wheels/torch-2.9.1+rocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl"
TRITON_WHL="/home/mick/wheels/triton-3.5.1+rocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="${SCRIPT_DIR}/tools"

# Never source ~/ai/env.sh before PyTorch: its llama.cpp LD_LIBRARY_PATH shadows /opt/rocm-7.2.1/lib
export HF_HOME="${HF_HOME:-$HOME/ai/caches/huggingface}"
export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"

mkdir -p "$TOOLS_DIR"

if [ ! -d "$VENV_DIR" ]; then
  echo "[setup] Creating venv at $VENV_DIR using python3.12..."
  if command -v python3.12 >/dev/null 2>&1; then
    python3.12 -m venv "$VENV_DIR"
  else
    python3 -m venv "$VENV_DIR"
  fi
fi

PY="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

echo "[setup] Upgrading pip/wheel/setuptools..."
"$PY" -m pip install --upgrade pip setuptools wheel

if ! "$PY" -c "import torch; assert torch.version.hip" 2>/dev/null; then
  echo "[setup] Installing local ROCm torch & triton wheels..."
  "$PIP" install --no-deps "$TORCH_WHL" "$TRITON_WHL"
  # Install standard torch runtime dependencies from PyPI without overwriting ROCm torch
  "$PIP" install filelock typing-extensions sympy networkx jinja2 fsspec
else
  echo "[setup] ROCm torch already installed."
fi

echo "[setup] Installing transformers, accelerate, datasets, optimum, onnxruntime, opencc, openai, gguf..."
"$PIP" install \
  "transformers>=4.51,<5" \
  "accelerate>=1.4" \
  "datasets>=3.0" \
  "pyarrow>=18.0" \
  "optimum[onnxruntime]" \
  "onnx>=1.16" \
  "onnxruntime>=1.19" \
  "opencc-python-reimplemented" \
  "openai>=1.60" \
  "httpx>=0.27" \
  "sentencepiece" \
  "protobuf" \
  "safetensors" \
  "huggingface_hub>=0.28" \
  "gguf>=0.14" \
  "tqdm" \
  "scipy" \
  "numpy" \
  "packaging"

echo "[setup] Downloading official b8407 convert_hf_to_gguf.py..."
curl -fsSL "https://raw.githubusercontent.com/ggml-org/llama.cpp/b8407/convert_hf_to_gguf.py" -o "$TOOLS_DIR/convert_hf_to_gguf.py"

echo "[setup] Verifying convert_hf_to_gguf.py --help..."
"$PY" "$TOOLS_DIR/convert_hf_to_gguf.py" --help >/dev/null

echo "[setup] Verifying GPU BF16 & imports..."
"$PY" - <<'PYEOF'
import torch, transformers, accelerate, datasets, optimum, onnx, onnxruntime, opencc, openai, gguf
from transformers import Gemma3ForCausalLM, BartForConditionalGeneration, AutoTokenizer, BertTokenize
from optimum.onnxruntime import ORTModelForSeq2SeqLM
print("Python:", __import__("sys").version.split()[0])
print("torch:", torch.__version__, "hip:", torch.version.hip, "cuda_avail:", torch.cuda.is_available())
assert torch.cuda.is_available(), "ROCm GPU not available!"
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} ({props.total_memory / 1024**3:.2f} GB), bf16={torch.cuda.is_bf16_supported()}")
x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
y = x @ x.T
print("BF16 matmul check:", y.shape, float(y.mean()))
print("transformers:", transformers.__version__)
print("onnxruntime:", onnxruntime.__version__, "providers:", onnxruntime.get_available_providers())
print("opencc:", getattr(opencc, "__version__", "ok"))
print("ALL CHECKS PASSED")
PYEOF
