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
python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger_eng')]"

python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
if torch.cuda.is_available():
    print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python -m pytest -q
cat <<'MSG'

Setup OK. Next steps:
  source .venv/bin/activate
  wandb login                                   # once; or add --set wandb.mode=offline / wandb.enabled=false
  bash scripts/export_abstentionbench.sh        # once, for the abstention benchmark (optional)
  bash scripts/run_3070_study.sh smoke          # ~30 min pipeline check on an RTX 3070
MSG
