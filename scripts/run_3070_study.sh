#!/usr/bin/env bash
# The RTX 3070 study, stage by stage. Every stage resumes where it stopped, so it is safe to
# Ctrl-C, reboot, or run stages on different days.
#
#   bash scripts/run_3070_study.sh smoke            # ~30 min: check everything works, look at outputs
#   bash scripts/run_3070_study.sh transfer-0.6b    # Study A, 0.6B   (~1-2 days)
#   bash scripts/run_3070_study.sh transfer-1.7b    # Study A, 1.7B   (~1.5-2 days)
#   bash scripts/run_3070_study.sh transfer-4b      # Study A, 4B 4-bit (~1 day)
#   bash scripts/run_3070_study.sh lora-0.6b        # Study B, LoRA r8 and r1 at 0.6B
#   bash scripts/run_3070_study.sh attention        # Study C, attention + sink controls
#   bash scripts/run_3070_study.sh data-efficiency  # Study D, soft prompt vs LoRA vs data size
#   bash scripts/run_3070_study.sh judge            # LLM-judge the refusal/abstention outputs
#   bash scripts/run_3070_study.sh all              # everything above except smoke, in order
#
# Extra arguments are config overrides applied to every sweep, e.g.  wandb.mode=offline
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || true
STAGE=${1:-smoke}
shift || true
EXTRA=("$@")
mkdir -p logs

sweep() {  # sweep <config> [overrides...]
  local cfg=$1; shift
  echo "=== $(date '+%F %T')  $cfg $*"
  python -m ssp.sweep --config "$cfg" --set ${EXTRA[@]+"${EXTRA[@]}"} "$@" 2>&1 | tee -a "logs/3070_${STAGE}.log"
}

run_stage() {
  case "$1" in
    smoke)
      sweep configs/3070/smoke.yaml
      python -m ssp.summarize runs/smoke_qwen3-0.6b/eval.jsonl --examples 3 --target squad \
        --out runs/smoke_qwen3-0.6b/summary_with_examples.md ;;
    transfer-0.6b) sweep configs/3070/qwen3-0.6b.yaml ;;
    transfer-1.7b) sweep configs/3070/qwen3-1.7b.yaml ;;
    transfer-4b)   sweep configs/3070/qwen3-4b-4bit.yaml ;;
    lora-0.6b)
      sweep configs/3070/qwen3-0.6b_lora.yaml
      sweep configs/3070/qwen3-0.6b_lora.yaml name=lora-r1_qwen3-0.6b train.lora_r=1 train.lora_alpha=2 ;;
    attention)
      for size in 0.6B 1.7B; do
        for place in system user; do
          sweep configs/3070/attention.yaml "name=attention_qwen3-${size,,}_${place}" \
            "model.name=Qwen/Qwen3-${size}" "model.placement=${place}"
        done
      done ;;
    data-efficiency)
      for n in 64 256 1024 4096; do
        sweep configs/3070/data_efficiency.yaml "name=data-efficiency_soft_n${n}" "data.n_train=${n}"
        sweep configs/3070/data_efficiency.yaml "name=data-efficiency_lora_n${n}" "data.n_train=${n}" train.method=lora
      done ;;
    judge)  # every finished experiment; the saved config.resolved.json says where its data lives
      for d in runs/*/; do
        [[ -f "$d/eval.jsonl" && -f "$d/config.resolved.json" ]] || continue
        python -m ssp.judge --config "$d/config.resolved.json" --judge-model Qwen/Qwen3-8B --load-in-4bit
      done ;;
    all)
      for s in transfer-0.6b lora-0.6b attention data-efficiency transfer-1.7b transfer-4b judge; do run_stage "$s"; done ;;
    *) echo "unknown stage '$1' (see the header of this script)"; exit 1 ;;
  esac
}
run_stage "$STAGE"
