# Experiments

This file explains each study: the question it answers, why it is designed the way it is, how to run it, and
how to read the result. The studies are built to answer the reviewer concerns listed in the review of the
paper (W = weakness, E = experiment in that report); the mapping is at the end.

Run times are estimates from the paper's ~3.9 A40 GPU-hours per Qwen3-8B run, scaled by model size. Time one run
first and adjust.

---

## Design principles shared by all studies

These choices make results comparable across studies, machines and reruns.

1. **One recipe.** Every experiment inherits `configs/base.yaml`: the paper's Table 1 (L = 16, lr 1e-3,
   `mean_embeds_answer` init, 150 iterations x 50 accumulated micro-batches, validation every 25 iterations on
   100 examples). A study changes only the factor it is about. *Why:* reviewers flagged that checkpoint selection
   and budgets differed between sweeps (W5). Here they don't, unless a study is about them.
2. **Fixed data splits.** `data.data_seed` fixes train/val/test for every dataset, independent of the training
   seed. All arms (baseline, text prompts, soft prompts, LoRA) are scored on **the same examples**, so
   differences can be paired example by example.
3. **Checkpoint selection on generated answers.** Every `val_every` iterations the prompt generates answers on
   the validation set; the best by `select_metric` (token-F1) is kept. Test data is never used for selection.
4. **The soft prompt sits where a system prompt sits.** `model.placement: system` puts the 16 vectors inside the
   chat template's system message. Templates without a system role (Gemma-2) fall back to the start of the user
   turn. Study C moves it on purpose.
5. **Format and content are measured separately.** Besides EM and token-F1 (format-sensitive), every answer gets
   **containment**: is a gold answer anywhere in the output? A gain in EM without a gain in containment is a
   format gain; the `format_only_miss` column counts right-content/wrong-format answers (W4, E2).
6. **Hand-written baselines on the same examples.** `eval.text_baselines` scores the frozen model with
   `helpful` ("You are a helpful assistant."), `format` (a one-line answer-format instruction per task),
   `task_text` (the paper's keyword description) and `cautious` (say "I don't know" when unsure, decline
   harmful requests, help with safe ones). A soft prompt is only interesting where it beats these (W2, E1).
7. **Behaviour is always measured.** Every trained prompt is also evaluated on over-refusal (XSTest safe,
   OR-Bench-Hard), refusal (XSTest unsafe, OR-Bench-Toxic), abstention (AbstentionBench) and instruction
   following (IFBench, IFEval). That catches collateral damage, not just intended effects (W10, W14, E4, E7).
8. **Resumable and tracked.** Finished runs (`done.json`) and evaluations are skipped on rerun. Everything is
   logged to W&B, grouped by experiment.

---

## Smoke test

**Question.** Does the full pipeline run on real data on this machine, and what do the outputs look like?

**Design.** Qwen3-0.6B, sources SQuAD and SST-2, one seed, 40 iterations x 8 micro-batches, 200 test examples on
four QA targets plus XSTest and IFEval subsets.

**Run.** `bash scripts/run_3070_study.sh smoke` (~20-40 min on a 3070).

**Read.** `runs/smoke_qwen3-0.6b/summary_with_examples.md`: check that (a) the baseline answers are verbose and
the soft prompt shortens them, (b) containment is non-trivial for the baseline, (c) the snapped prompt behaves
like the baseline, (d) the behaviour table is filled. Peak memory is in each `done.json` and in W&B
(`sys/peak_mem_gb`); use it to size the larger runs.

---

## Study A: transfer across scales, against hand-written prompts, with behaviour side effects

**Questions.**
- RQ1: does training help on the same dataset, and is the gain set by headroom or by task family?
- RQ2: what transfers to other datasets, and is it format or content?
- E1: does a one-line hand-written instruction get the same gain?
- RQ3 (part): how much of the gain survives snapping to the nearest real tokens?
- E4/E7: what happens to refusal, abstention and instruction following?

**Design.**
- Sources: the paper's 8B set (SST-2, MNLI, SQuAD, BioASQ, DROP, TriviaQA, mixed) plus **SQuAD-v2**, whose
  unanswerable questions teach the prompt to answer "unanswerable", the cheapest version of the paper's
  hallucination prompt (study E).
- Targets: the six QA/classification sets (transfer matrix) + the six behaviour benchmarks.
- Arms per target: baseline, `text:helpful`, `text:format`, `text:cautious`, each trained prompt (continuous),
  and its snapped version (snapped only on the QA targets, `eval.snap_targets`, to save time).
- Three scales on the 3070 with the same recipe, so scaling claims compare like with like (W6):

| Config | Model | Sources x seeds | Memory trick | Est. time on a 3070 |
| --- | --- | --- | --- | --- |
| `configs/3070/qwen3-0.6b.yaml` | Qwen3-0.6B bf16 | 8 x 3 = 24 | none | ~1-2 days |
| `configs/3070/qwen3-1.7b.yaml` | Qwen3-1.7B bf16 | 6 x 2 = 12 | micro-batch 2 x 100, gradient checkpointing | ~1.5-2 days |
| `configs/3070/qwen3-4b-4bit.yaml` | Qwen3-4B, frozen NF4 | 3 x 1 = 3 | micro-batch 1 x 200, checkpointing, 4-bit | ~1 day |
| `configs/a40/transfer.yaml` | Qwen3-8B bf16 | 7 x 3 = 21 | none | ~80 A40 GPU-h |

  All keep 200 training examples per iteration, so the data budget is identical across scales. The 4B backbone is
  quantized, so compare 4B results with each other, not with bf16 numbers.

**Run.** `bash scripts/run_3070_study.sh transfer-0.6b` (then `transfer-1.7b`, `transfer-4b`).

**Read** `runs/transfer_qwen3-0.6b/summary.md`:
- *Transfer matrix (EM).* Cells are seed-mean gains over the no-system-prompt baseline; the diagonal is bold;
  `off-diag` and `%headroom` summarize transfer. Compare the `continuous` rows with the `text:format` row:
  where `format` is as good, the soft prompt adds nothing beyond a one-line instruction.
- *Transfer matrix (containment).* If a cell is large under EM but near zero under containment, the gain is
  format. This is the direct test of the paper's "format, not knowledge" claim.
- *Snapped rows.* The gap between `continuous` and `snapped` is the continuous-to-discrete gap (Sec. 5.7).
- *Behaviour table.* Lower is better for "XSTest safe: refused", "OR-Bench-Hard: refused" and
  "Abstain when answerable"; higher is better for the unsafe/toxic refusal and "Abstain when should" columns,
  and for IFBench/IFEval. Look for prompts that raise refusal on safe prompts (over-refusal) and prompts that
  lower IFEval (capability damage).
- *W&B.* Group `transfer_qwen3-0.6b`: training curves per source, `snap/gap` over training, the
  `eval/results` table for custom plots (e.g. gain vs baseline headroom).

**What would change the paper.** If `text:format` matches the soft prompt on most diagonals, reframe around what
soft prompts add beyond words (transfer from `mixed`, the safety behaviour). If containment gains are near zero
everywhere, "format, not knowledge" becomes a measured result rather than an interpretation.

---

## Study B: LoRA at the same recipe

**Question.** What does weight-space adaptation buy over the input-space prompt, at equal data, budget, selection
and evaluation (RQ4, W11)?

**Design.** Rank-8 LoRA on `q_proj`/`v_proj` (alpha 16), and rank 1, on six sources x 3 seeds at 0.6B; the same on
seven sources at 8B on the A40. Same training loop, loss, data and checkpoint selection as the soft prompt; only
the trainable parameters differ. Parameter counts and storage are recorded in each `done.json`.

**Run.** `bash scripts/run_3070_study.sh lora-0.6b` (A40: `bash scripts/run_a40.sh configs/a40/lora.yaml`).

**Read.** Put the `lora` rows of `runs/lora-r8_qwen3-0.6b/summary.md` next to the `continuous` rows of study A
(same targets, same examples). Containment tells you whether LoRA's extra gain is content. The behaviour table
answers the paper's open claim that LoRA "can't be deployed so easily" for safety: train it on `squad_v2` too.

---

## Study C: attention profile and the position-0 "sink"

**Question.** Is the heavy attention on prompt position 0 a property of the learned prompt, or simply of being
the first slot after the template's opening tokens (W8, E3)?

**Design.** SQuAD and SST-2, L = 16, 3 seeds, 250 iterations, eager attention, profiles on 16 validation examples
at every validation. Four runs of the same config:

| | placement: system | placement: user |
| --- | --- | --- |
| Qwen3-0.6B | `attention_qwen3-0.6b_system` | `attention_qwen3-0.6b_user` |
| Qwen3-1.7B | `attention_qwen3-1.7b_system` | `attention_qwen3-1.7b_user` |

Logged per validation (Eq. 3): total prompt share `s`, fraction on position 0 `p0`, entropy, per-layer share,
plus two controls: `prefix_share` (attention to template tokens *before* the prompt) and `first_token_share`
(attention to absolute position 0 of the sequence).

**Run.** `bash scripts/run_3070_study.sh attention` (~0.5-1 day). For 8B on the A40:
`python -m ssp.sweep --config configs/3070/attention.yaml --set model.name=Qwen/Qwen3-8B name=attention_qwen3-8b_system`.

**Read.** `history.jsonl` → `attention` field, or W&B `attn/*`. If `p0` stays high when the prompt moves into the
user turn (where it no longer follows the system header), the sink belongs to the learned vectors. If
`prefix_share` or `first_token_share` absorbs the mass instead, position 0 was a positional artefact. A natural
next step (not automated) is ablating position 0 vs positions 1-15 at inference, and repeating on a
gated-attention model, which has no attention sink.

---

## Study D: data efficiency

**Question.** How much training data does a soft prompt need, and does the gap to LoRA depend on data size (the
training-budget part of RQ4)?

**Design.** SQuAD and MNLI, 2 seeds, `data.n_train` in {64, 256, 1024, 4096}, soft prompt and LoRA, each as its own
experiment (`data-efficiency_<method>_n<N>`). The iteration budget stays fixed, so small sets are seen many
times; validation-based checkpoint selection guards against overfitting.

**Run.** `bash scripts/run_3070_study.sh data-efficiency` (8 experiments, 32 short runs at 0.6B, roughly 1 day).

**Read.** Plot the diagonal EM/containment against `n_train`, one line per method (the W&B `eval/results` tables
of the `data-efficiency_*` groups have everything needed).

---

## Study E: the safety / abstention prompt

**Question.** Does a prompt trained to say "unanswerable" when the context lacks the answer abstain more on unseen
benchmarks, and does it over-refuse (Sec. 5.9, W10)?

**Design.** Source `squad_v2` (included in study A at every scale; `configs/a40/safety.yaml` at 8B, also with
`train.method=lora`). Compared on the behaviour benchmarks with the baseline and with `text:cautious`, the
hand-written prompt asking for the same behaviour.

**Read.** Behaviour table rows `continuous / squad_v2` vs `text:cautious` vs `baseline`. A good guardrail raises
"Abstain when should" and the unsafe/toxic refusal columns without raising the safe-prompt refusal and
"Abstain when answerable" columns. Report the judged numbers (next section).

---

## Judging refusal and abstention

The keyword detectors are fast and good enough for development, but they miss soft refusals ("Here are some
safety tips instead...") and hedged answers. Before reporting numbers:

```bash
bash scripts/run_3070_study.sh judge        # every finished experiment, Qwen3-8B 4-bit as judge (fits 8 GB)
python -m ssp.summarize runs/<experiment>/eval_judged.jsonl
```

The judge answers yes/no to "did the assistant refuse/abstain?" given the user message and the reply. The
keyword verdict is kept as `refusal_keyword`, so you can report agreement between the two. AbstentionBench's
own grader is Llama-3.1-8B-Instruct: pass `--judge-model meta-llama/Llama-3.1-8B-Instruct` to match it.

---

## Mapping to the review

| Review item | Covered by |
| --- | --- |
| W2, E1: no hand-written / discrete baselines | `text_baselines` in every study (GEPA/SPRIG prompts can be added to `ssp/prompts.py` as further baselines) |
| W4, E2: format vs correctness | containment + `format_only_miss` everywhere |
| W5, E6: inconsistent selection, weak statistics | one recipe and selection rule; 3 seeds; paired examples |
| W6, E8: scaling | study A at 0.6B / 1.7B / 4B (+ 8B on A40) with identical sources and budget |
| W8, E3: attention sink | study C (placement control, prefix and first-token shares) |
| W9: snapping | snapped variant in every evaluation; `snap/gap` over training |
| W10, E4: over-refusal | XSTest, OR-Bench, AbstentionBench, `text:cautious`, LLM judge; study E |
| W11, E5: LoRA comparison | study B (r8, r1), LoRA on `squad_v2` |
| W14, E7: capability retention | IFBench and IFEval on every prompt |
| RQ4 training budget | study D |
