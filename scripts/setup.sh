#!/usr/bin/env bash
# One-time setup on any Linux box with an NVIDIA GPU (RTX 3070 desktop, A40 server, rented cloud GPU).
#   bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "WARNING: no NVIDIA GPU visible"
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -r requirements.txt

python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if torch.cuda.is_available():
    print("bf16 supported:", torch.cuda.is_bf16_supported())
EOF

python -m pytest -q
echo
echo "Setup OK. Next:  source .venv/bin/activate && bash scripts/smoke_3070.sh"
