#!/usr/bin/env bash
# Long A40 job in the background, safe to log out. Re-running resumes where it stopped.
#   bash scripts/run_a40.sh                       # soft-prompt transfer sweep (configs/a40.yaml)
#   bash scripts/run_a40.sh configs/a40_lora.yaml  # LoRA comparison
#   bash scripts/run_a40.sh configs/a40.yaml --set "sources=['squad']" "seeds=[0]"   # one run first
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:-configs/a40.yaml}
shift || true
mkdir -p logs
LOG="logs/$(basename "$CONFIG" .yaml)_$(date +%Y%m%d-%H%M%S).log"
nohup bash -c "source .venv/bin/activate && python -m ssp.sweep --config $CONFIG $*" > "$LOG" 2>&1 &
echo "started PID $! -> $LOG"
echo "follow with: tail -f $LOG"
