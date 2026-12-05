#!/usr/bin/env bash
# Real-data smoke test on a small GPU (RTX 3070, 8 GB): Qwen3-0.6B, 2 sources, 1 seed.
# Prints the transfer matrix and side-by-side outputs (baseline vs format prompt vs soft prompt).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || true

python -m ssp.sweep --config configs/rtx3070_smoke.yaml "$@"
python -m ssp.summarize runs/rtx3070_smoke/eval.jsonl --metric em contain --examples 3 \
  --out runs/rtx3070_smoke/summary_with_examples.md
echo
echo "Per-validation training curves: runs/rtx3070_smoke/soft/*/seed0/history.jsonl"
