#!/usr/bin/env bash
# One-time export of AbstentionBench (fast subset, ~2.1k questions) to data/abstentionbench_fast.jsonl.
# The hub version is built by a dataset script, which needs datasets==3.6.0, so this uses its own venv.
# GPQA (one of the 20 sources) is gated: accept its terms on huggingface.co and `huggingface-cli login` first.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
python3 -m venv .venv-abstention
.venv-abstention/bin/pip install -q -U pip
.venv-abstention/bin/pip install -q "datasets==3.6.0" gdown pandas pydantic jsonlines requests wget numpy \
  torch --extra-index-url https://download.pytorch.org/whl/cpu
.venv-abstention/bin/python scripts/export_abstentionbench.py --out data/abstentionbench_fast.jsonl "$@"
echo "Done. You can delete .venv-abstention now."
