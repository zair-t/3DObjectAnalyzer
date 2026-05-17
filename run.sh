#!/usr/bin/env bash
# Launch the 3D Object Analyzer web app using the torch venv.
set -e

VENV="$HOME/PythonEnvironments/_3_11_10/torch"
APP_DIR="$(cd "$(dirname "$0")" && pwd)"

source "$VENV/bin/activate"
cd "$APP_DIR"

if ! nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi cannot communicate with the NVIDIA driver."
    echo "Inference would fall back to CPU or fail. Fix the driver/CUDA state, then restart."
    exit 1
fi

python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print(
        "ERROR: PyTorch cannot initialize CUDA "
        f"(torch={torch.__version__}, cuda_build={torch.version.cuda}).",
        file=sys.stderr,
    )
    sys.exit(1)

print(f"CUDA OK: {torch.cuda.get_device_name(0)}")
PY

# Free port 7860 if something is already using it
PORT=7860
if lsof -ti tcp:$PORT &>/dev/null; then
    echo "Port $PORT is busy, killing existing process..."
    lsof -ti tcp:$PORT | xargs kill -9 2>/dev/null || true
    sleep 1
fi

echo "Starting 3D Object Analyzer at http://localhost:$PORT"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
GRADIO_SERVER_PORT=$PORT python app.py
