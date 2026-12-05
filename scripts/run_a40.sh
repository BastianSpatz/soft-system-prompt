#!/usr/bin/env bash
# Long A40 job in the background, safe to log out. Re-running resumes where it stopped.
#   bash scripts/run_a40.sh                                   # configs/a40/transfer.yaml
#   bash scripts/run_a40.sh configs/a40/lora.yaml
#   bash scripts/run_a40.sh configs/a40/transfer.yaml "sources=['squad']" "seeds=[0]"   # one run first
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:-configs/a40/transfer.yaml}
shift || true
mkdir -p logs
LOG="logs/$(basename "$(dirname "$CONFIG")")_$(basename "$CONFIG" .yaml)_$(date +%Y%m%d-%H%M%S).log"
SET=()
if [[ $# -gt 0 ]]; then SET=(--set "$@"); fi
nohup bash -c 'source .venv/bin/activate && python -m ssp.sweep --config "$0" "${@}"' "$CONFIG" "${SET[@]}" > "$LOG" 2>&1 &
echo "started PID $! -> $LOG"
echo "follow with: tail -f $LOG"
