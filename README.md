# soft-system-prompt

Code for *Soft System Prompt Optimization and Analysis for Instruction-Tuned Language Models*: train a soft
system prompt on a frozen chat model, evaluate it across datasets, snap it to real tokens, profile its attention,
and compare with LoRA and with hand-written system prompts.

Same code on any GPU, from an RTX 3070 (8 GB, Qwen3-0.6B) to an A40 (48 GB, Qwen3-8B). Only the config changes.

## Quick start

```bash
git clone git@github.com:BastianSpatz/soft-system-prompt.git && cd soft-system-prompt
bash scripts/setup.sh                # venv, dependencies, 26 CPU tests (~5 s)
source .venv/bin/activate
bash scripts/smoke_3070.sh           # real data, Qwen3-0.6B, ~20-40 min on a 3070
```

The smoke run prints a transfer matrix (gain over the no-system-prompt baseline) and side-by-side outputs:

```
**56be4db0...**  gold: ['Denver Broncos']
- baseline: 'The Denver Broncos won Super Bowl 50, defeating ...'   (em=0, contain=1)
- text:format/format: 'Denver Broncos'                            (em=1, contain=1)
- continuous/squad: 'Denver Broncos'                              (em=1, contain=1)
- snapped/squad: 'The Denver Broncos won ...'                     (em=0, contain=1)
```
(Illustrative. Your numbers come from your run.)

## Scaling up

| Config | GPU | Model | What it reproduces | Runs | Rough time |
| --- | --- | --- | --- | --- | --- |
| `rtx3070_smoke.yaml` | 8 GB | Qwen3-0.6B | pipeline check, example outputs | 2 | 20-40 min |
| `rtx3070.yaml` | 8 GB | Qwen3-0.6B | 0.6B transfer grid (6 sources x 3 seeds) | 18 | 1-2 days |
| `attention.yaml` | 8 GB (0.6B) / 48 GB (8B) | any Qwen3 | Sec. 5.6 attention profile + sink controls | 6 | 0.5-1 day |
| `a40.yaml` | 48 GB | Qwen3-8B | Fig. 1 soft-prompt transfer + E1 text baselines | 21 | ~80 GPU-h |
| `a40_lora.yaml` | 48 GB | Qwen3-8B | Sec. 5.10 LoRA rank 8 (rank 1 via `--set`) | 21 | ~65 GPU-h |

Times are estimates from the paper's 3.9 GPU-h per 8B run. Do one run first and scale:

```bash
python -m ssp.sweep --config configs/a40.yaml --set "sources=['squad']" "seeds=[0]"
bash scripts/run_a40.sh configs/a40.yaml          # then the full sweep in the background (resumable)
```

Any setting can be overridden from the command line, e.g. a bigger model on the 3070:
`--set model.name=Qwen/Qwen3-1.7B train.micro_batch=2 train.grad_checkpointing=true`,
or 4-bit for 4B: `model.load_in_4bit=true` (needs `bitsandbytes`).

## Commands

| Command | Does |
| --- | --- |
| `python -m ssp.sweep --config C` | train every (source, seed), then evaluate and summarize; skips finished work |
| `python -m ssp.train --config C --source squad --seed 0` | one training run |
| `python -m ssp.evaluate --config C` | evaluate all finished runs on all targets (baseline, text prompts, continuous, snapped, LoRA) |
| `python -m ssp.summarize runs/NAME/eval.jsonl --metric em contain --examples 3` | transfer matrices + example outputs |

## Outputs

```
runs/<name>/
  soft/<source>/seed<k>/prompt.pt       best prompt [L, d] + init + last + metadata
  soft/<source>/seed<k>/history.jsonl   per validation: loss, val EM/F1/containment/length,
                                        snapped score + gap + snapped tokens, manifold cosine, attention
  lora/<source>/seed<k>/adapter/        LoRA runs
  eval.jsonl                            every prediction with its scores
  summary.md                            transfer matrices
```

## Method, mapped to the paper

- **Soft prompt** (Sec. 3.1): `L x d` trainable matrix in the **system-message slot** of the chat template
  (`model.placement: system`; falls back to the start of the user turn for templates without a system role, e.g. Gemma-2;
  `prefix` puts it before BOS). Loss = Eq. 1, per-example mean CE over answer tokens + end-of-turn token.
- **Checkpoint selection**: generate on the validation set every `val_every` iterations, keep the best by `select_metric`.
- **Initializations** (Sec. 3.2): `mean_embeds_answer`, `mean_embeds_question` (k-means), `topk`, `random_vocab`, `text`, `task_text`.
- **Snap validation** (Sec. 3.3, Eq. 2): nearest non-special token by cosine, evaluated in parallel; gap logged.
- **Attention** (Sec. 3.4, Eq. 3): `s`, `p0`, entropy, per-layer share, plus two controls reviewers will ask about:
  attention to template tokens *before* the prompt and to absolute position 0.
- **Metrics**: EM, token-F1, **containment** (gold answer anywhere in the output: content, independent of format),
  answer length, refusal rate, optional rescaled BERTScore-F1 (`eval.bertscore: true`, `pip install bert-score`).
- **E1 baselines**: `eval.text_baselines: [helpful, task_text, format]` scores hand-written system prompts on the same examples.

## Check before the real runs

1. **Input format** (`ssp/prompts.py: USER_TEMPLATES`) and **placement**: set them to what the paper used.
2. **Dataset sources** (`ssp/data.py`): SQuAD, DROP, TriviaQA (rc.nocontext), GLUE, GSM8K, XSUM from the HF hub;
   BioASQ from MRQA's test split, carved into train/val/test. `mixed` = equal share of the six main sources.
   XSUM's hub version may need `trust_remote_code`; swap the source if it fails.
3. **Qwen3 thinking** is off (`model.thinking: false`).

## Not yet included

Hallucination/safety evaluation (HaluEval, PopQA, SimpleQA, prompt injection, XSTest/OR-Bench), the auxiliary
semantic loss (disabled in the paper), and GEPA/SPRIG optimized prompts (add them as `text_baselines` entries).

## Tests

`python -m pytest -q` runs everything on a tiny random Qwen3 model on CPU: chat-template slots (with and without a
system role), padding and label masks, a finite-difference gradient check, all six initializations, snapping,
attention profiling, LoRA train/restore, evaluation resume, and the full sweep CLI.
