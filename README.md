# soft-system-prompt

Code for *Soft System Prompt Optimization and Analysis for Instruction-Tuned Language Models*.

It trains a **soft system prompt** (16 learned vectors in the system-message slot of a frozen chat model) and
measures what it changes: accuracy and answer format across datasets, how much survives snapping to real tokens,
where attention goes, how it compares with LoRA and with hand-written system prompts, and how it shifts
refusal, abstention and instruction following.

The same code runs on an **RTX 3070 (8 GB)** for Qwen3-0.6B / 1.7B / 4B-4bit and on an **A40 (48 GB)** for
Qwen3-8B. Only the config changes. Every run is tracked in **Weights & Biases** and resumes after interruption.

| Doc | What's in it |
| --- | --- |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | every study: the question, the design, how to run it, how to read the result |
| [docs/DATASETS.md](docs/DATASETS.md) | every dataset: source, splits, size, metric, caveats |

## Quick start

```bash
git clone https://github.com/BastianSpatz/soft-system-prompt.git && cd soft-system-prompt
bash scripts/setup.sh                       # venv, dependencies, ~45 CPU tests (under a minute)
source .venv/bin/activate
wandb login                                 # once (or run with: wandb.mode=offline)
bash scripts/export_abstentionbench.sh      # once, optional: the abstention benchmark
bash scripts/run_3070_study.sh smoke        # ~30 min on an RTX 3070: real data, end to end
```

The smoke run ends with a transfer matrix, a behaviour table and side-by-side answers, e.g.:

```
**56be4db0...**  gold: ['Denver Broncos']
- baseline: 'The Denver Broncos won Super Bowl 50, defeating ...'   (em=0, contain=1)
- text:format/format: 'Denver Broncos'                            (em=1, contain=1)
- continuous/squad: 'Denver Broncos'                              (em=1, contain=1)
- snapped/squad: 'The Denver Broncos won ...'                     (em=0, contain=1)
```
(Illustrative: your numbers come from your run.)

## Experiments at a glance

| Study | Question | 3070 command | A40 config |
| --- | --- | --- | --- |
| Smoke | does everything run, what do outputs look like? | `run_3070_study.sh smoke` | - |
| A. Transfer + behaviour | when do soft prompts help, what transfers, format or content? vs hand-written prompts? safety side effects? | `transfer-0.6b`, `transfer-1.7b`, `transfer-4b` | `configs/a40/transfer.yaml` |
| B. LoRA | what does weight-space adaptation add at equal recipe? | `lora-0.6b` | `configs/a40/lora.yaml` |
| C. Attention | is position 0 a learned sink or just the first slot? | `attention` | `--set model.name=Qwen/Qwen3-8B` on `configs/3070/attention.yaml` |
| D. Data efficiency | how much data does a soft prompt need vs LoRA? | `data-efficiency` | - |
| E. Safety prompt | does a prompt trained on SQuAD-v2 abstain more, and at what cost? | part of A (`squad_v2` source) | `configs/a40/safety.yaml` |
| Judge | paper-grade refusal/abstention labels | `judge` | `python -m ssp.judge --config ...` |

Run time estimates and the reasoning behind each design are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Commands

| Command | Does |
| --- | --- |
| `python -m ssp.sweep --config C [--set k=v ...]` | train every (source, seed), evaluate, write `summary.md`; skips finished work |
| `python -m ssp.train --config C --source squad --seed 0` | one training run |
| `python -m ssp.evaluate --config C` | evaluate all finished runs on all targets |
| `python -m ssp.summarize runs/NAME/eval.jsonl --examples 3 --target squad` | transfer matrices, behaviour table, example outputs |
| `python -m ssp.judge --config runs/NAME/config.resolved.json --judge-model Qwen/Qwen3-8B --load-in-4bit` | LLM-judge refusal/abstention, writes `eval_judged.jsonl` |
| `bash scripts/run_a40.sh configs/a40/transfer.yaml` | long A40 job in the background (resumable) |

Any config value can be overridden: `--set model.name=Qwen/Qwen3-1.7B train.micro_batch=2 wandb.mode=offline`.

## Configs

```
configs/base.yaml              shared recipe (paper Table 1), evaluation targets, W&B settings
configs/3070/base.yaml         8 GB defaults (Qwen3-0.6B, 500 test examples per target)
configs/3070/*.yaml            smoke, qwen3-0.6b, qwen3-1.7b, qwen3-4b-4bit, qwen3-0.6b_lora, attention, data_efficiency
configs/a40/*.yaml             transfer (Qwen3-8B), lora, safety
```
A config starts with `base: <file>` and overrides only what differs.

## Outputs

```
runs/<experiment>/
  config.resolved.json                  the exact settings used
  soft|lora/<source>/seed<k>/
      prompt.pt | adapter/              best soft prompt [L, d] (+ init, last) or LoRA adapter
      history.jsonl                     per validation: loss, EM/F1/containment/length, snapped score,
                                        snapped tokens, manifold cosine, attention statistics
      done.json                         best iteration, params, storage, time, peak memory
  eval.jsonl                            every prediction with its scores
  eval_judged.jsonl                     same, with LLM-judged refusal/abstention (after `ssp.judge`)
  summary.md                            transfer matrices (EM, containment, F1) + behaviour table
  sweep.log
```

## Weights & Biases

On by default (`wandb.enabled: true`, project `soft-system-prompt`). Runs are grouped by experiment name.

- **Train run** per source x seed: `train/loss` every iteration; at each validation `val/em|f1|contain|len_chars`,
  `snap/<metric>`, `snap/gap`, `snap/manifold_cos`, `attn/share_s|p0|entropy|prefix_share`, `sys/peak_mem_gb`;
  tables of example predictions and snapped tokens; summary with best iteration, parameters, storage, time.
- **Eval run** per experiment: `eval/results` table (one row per variant x source x seed x target, all metrics),
  `eval/examples`, and the transfer matrices and behaviour table as text.

Turn it off with `--set wandb.enabled=false` (or `WANDB_MODE=disabled`), or keep logs local with
`wandb.mode=offline` and `wandb sync` later. If W&B is not installed or not logged in, training continues untracked.

## Tests

`python -m pytest -q` runs on CPU with a tiny random Qwen3 model: chat-template slots (with and without a system
role), padding and label masks, a finite-difference gradient check, all initializations, snapping, attention
profiling, LoRA train/restore, evaluation resume, behaviour scoring (refusal, abstention, IFBench/IFEval
verifiers), the LLM judge, W&B logging (against a stand-in module), config inheritance, and the full sweep CLI.
