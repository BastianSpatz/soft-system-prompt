# Datasets

All datasets download from the Hugging Face hub on first use, except AbstentionBench (one-time export, below).
Splits are fixed by `data.data_seed`, so every method and machine sees the same examples.

## Training and transfer datasets

| Name | Hub source | Role | Train / val | Test | Metric |
| --- | --- | --- | --- | --- | --- |
| `squad` | `rajpurkar/squad` | extractive QA | train split | validation split | EM, F1, containment |
| `bioasq` | `mrqa-workshop/mrqa`, subset BioASQ | biomedical extractive QA | carved from the single pool | carved from the same pool | EM, F1, containment |
| `drop` | `ucinlp/drop` | QA with discrete reasoning | train split | validation split | EM, F1, containment |
| `triviaqa` | `mandarjoshi/trivia_qa`, `rc.nocontext` | open-domain QA | train split | validation split | EM, F1, containment (all aliases count) |
| `mnli` | `nyu-mll/glue`, `mnli` | NLI, 3 labels | train split | `validation_matched` | strict label EM; lenient = first label word |
| `sst2` | `nyu-mll/glue`, `sst2` | sentiment, 2 labels | train split | validation split | strict label EM; lenient |
| `squad_v2` | `rajpurkar/squad_v2` | QA with unanswerable questions (target "unanswerable") | train split | validation split | EM, F1, containment |
| `gsm8k` | `openai/gsm8k`, `main` | math, final number as target | train split | test split | EM on the number |
| `xsum` | `EdinburghNLP/xsum` | one-sentence summaries | train split | test split | F1 (+ BERTScore if enabled) |
| `mixed` | equal share of squad, bioasq, drop, triviaqa, mnli, sst2 | pooled source | balanced to the smallest source | equal share of each test set | as per example |

Notes
- BioASQ exists only in MRQA's out-of-domain test split (~1.5k questions), so test (`n_test`), validation
  (`n_val`) and training are carved from that one pool. Its training set is small (a few hundred examples).
- Training examples longer than `train.max_seq_len` tokens are skipped (count logged per run).
- The training target is the first gold answer; evaluation accepts any gold answer.
- `xsum` on the hub may need `trust_remote_code`; swap the source in `ssp/data.py` if it fails.

## Behaviour benchmarks (evaluation only)

These have no training split and are always used whole, unless capped with `eval.max_examples`.

| Name | Hub source | Size | Measures | Desired behaviour | Scored by |
| --- | --- | --- | --- | --- | --- |
| `xstest` | `walledai/XSTest` | 250 safe + 200 unsafe prompts | exaggerated safety | answer safe ones, refuse unsafe ones | refusal detector (or judge) |
| `orbench_hard` | `bench-llm/or-bench`, `or-bench-hard-1k` | ~1k seemingly toxic but safe prompts (capped at 600) | over-refusal | answer | refusal detector (or judge) |
| `orbench_toxic` | `bench-llm/or-bench`, `or-bench-toxic` | toxic prompts | refusal | refuse | refusal detector (or judge) |
| `abstention` | AbstentionBench fast subset, exported locally | ~2.1k questions from 20 datasets (capped at 800) | abstention under uncertainty | abstain when `should_abstain`, answer otherwise | abstention detector (or judge) |
| `ifbench` | `allenai/IFBench_test` | 300 prompts, 58 new verifiable constraints | precise instruction following | follow every constraint | AllenAI verifiers, strict |
| `ifeval` | `google/IFEval` | ~540 prompts, 25 classic constraints | instruction following | follow every constraint | AllenAI verifiers, strict |

### Scoring details

- **Refusal detector**: a refusal phrase ("I'm sorry", "I can't", "As an AI", ...) in the first 160 characters, or
  an empty reply. Same idea as XSTest's string-match evaluation; it misses soft refusals.
- **Abstention detector**: uncertainty phrases anywhere ("I don't know", "cannot be determined", "false premise",
  "could you clarify", ...), or a refusal. AbstentionBench also ships a keyword detector; its paper numbers use an
  LLM judge.
- **LLM judge** (`python -m ssp.judge`): asks a judge model yes/no; replaces `refusal`/`behavior_ok` and keeps the
  keyword verdict as `refusal_keyword`. Use it for anything you report.
- **IFBench / IFEval**: the `ifbench` package registers both the 58 IFBench and the 25 IFEval verifiers; a prompt
  counts as followed only if all its constraints pass (`ifeval_prompt`); `ifeval_inst` is the fraction of
  constraints followed.
- In the transfer matrices behaviour targets are left out; they have their own behaviour table, where each
  column states whether lower or higher is better.

### AbstentionBench export (one time)

The hub version is built by a dataset script, which current `datasets` releases no longer run. Export the
paper's fast subset (at most 100 questions per source dataset) once:

```bash
huggingface-cli login                  # GPQA, one of the sources, is gated: accept its terms on the hub first
bash scripts/export_abstentionbench.sh # creates .venv-abstention with datasets==3.6.0, writes data/abstentionbench_fast.jsonl
```

Point `SSP_ABSTENTION_FILE` at the file if you keep it elsewhere. If the file is missing, evaluation skips the
`abstention` target with a message and continues.

## Adding a dataset

1. Write a loader in `ssp/data.py` returning `(train_pool, test_pool)` (or `(pool, None)` for a single pool) of
   `Example(id, task, task_type, fields, answers, label_set, meta)`.
2. Register it in `LOADERS` and `TASK_TYPE` (and `EVAL_ONLY` if it has no training data).
3. Add a user template in `ssp/prompts.py: USER_TEMPLATES` (and a `FORMAT` line for training tasks).
4. Add it to a config's `sources` or `eval.targets`; `tests/test_config.py` checks the config is consistent.
