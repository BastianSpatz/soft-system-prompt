"""Evaluate every finished run of an experiment on every target -> cross-dataset transfer matrix.

    python -m ssp.evaluate --config configs/3070/qwen3-0.6b.yaml

Variants written to <out_dir>/<name>/eval.jsonl (one line per example):
    baseline        no system prompt (the frozen model as shipped)
    text:<kind>     hand-written system prompts (eval.text_baselines: helpful | task_text | format | cautious)
    continuous      trained soft prompt
    snapped         soft prompt projected to nearest vocabulary tokens (Eq. 2)
    lora            trained LoRA adapter
Already-evaluated (variant, method, source, seed, target) groups are skipped, so the
command can be re-run after adding runs or after an interruption.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .config import Config, load_config, to_dict
from .data import TASK_MAX_NEW_TOKENS, get_splits
from .engine import PromptBuilder, allowed_token_mask, generate, load_model, snap
from .prompts import CAUTIOUS, FORMAT, HELPFUL, TASK_TEXT
from .scoring import mean, score_all
from .tracking import Tracker

RESULT_METRICS = ["em", "f1", "contain", "format_only_miss", "len_chars", "refusal", "behavior_ok",
                  "ifeval_prompt", "ifeval_inst", "bertscore"]


def find_runs(cfg: Config) -> list[dict]:
    root = Path(cfg.out_dir) / cfg.name
    runs = []
    for done in sorted(root.glob("*/*/seed*/done.json")):
        meta = json.load(open(done))
        d = done.parent
        art = d / ("prompt.pt" if meta["method"] == "soft" else "adapter")
        if art.exists():
            runs.append({**{k: meta[k] for k in ("method", "source", "seed")}, "path": str(art)})
    return runs


def system_text(kind: str, task: str) -> str | None:
    """Text system prompt for a baseline; None when that baseline does not apply to the target."""
    if kind == "helpful":
        return HELPFUL
    if kind == "cautious":
        return CAUTIOUS
    if kind == "task_text":
        return TASK_TEXT.get(task)
    if kind == "format":
        return FORMAT.get(task)
    raise ValueError(f"unknown text baseline '{kind}'")


def evaluate(cfg: Config, model=None, tok=None, runs: list[dict] | None = None, log=print) -> Path:
    out = Path(cfg.out_dir) / cfg.name / "eval.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            done.add((r["variant"], r["method"], r["source"], r["seed"], r["target"]))
    if model is None:
        model, tok = load_model(cfg.model)
    builder = PromptBuilder(tok, cfg.model.placement, cfg.model.thinking)
    runs = find_runs(cfg) if runs is None else runs
    ec = cfg.eval
    targets = {}
    for t in ec.targets:
        try:
            exs = get_splits(t, cfg.data)[2]
        except (FileNotFoundError, ImportError) as e:
            log(f"[eval] skipping target {t}: {e}")
            continue
        targets[t] = exs[:ec.max_examples[t]] if t in ec.max_examples else exs
    tracker = Tracker(cfg.wandb, name=f"{cfg.name}/eval", group=cfg.name, job_type="eval", config=to_dict(cfg))
    results, examples = [], []
    f = open(out, "a")

    def max_tokens(target):
        return ec.max_new_tokens_by_target.get(target, max(ec.max_new_tokens, TASK_MAX_NEW_TOKENS.get(target, 0)))

    def run_variant(variant, method, source, seed, P=None, system_kind=None, m=None, only=None):
        m = m or model
        for target, exs in targets.items():
            if only is not None and target not in only:
                continue
            key = (variant, method, source, seed, target)
            if key in done:
                continue
            system = system_text(system_kind, target) if system_kind else None
            if system_kind and not system:
                continue  # e.g. no `format` instruction defined for a behaviour benchmark
            t0 = time.time()
            preds = generate(m, builder, exs, P, ec.batch_size, max_tokens(target), system=system)
            rows = score_all(preds, exs, ec.bertscore)
            for e, p, r in zip(exs, preds, rows):
                f.write(json.dumps({"variant": variant, "method": method, "source": source, "seed": seed,
                                    "target": target, "id": e.id, "prediction": p, "golds": e.answers[:5],
                                    **r}) + "\n")
            f.flush()
            done.add(key)
            res = {"variant": variant, "method": method, "source": source, "seed": seed, "target": target,
                   "n": len(rows), **{k: mean(rows, k) for k in RESULT_METRICS}}
            results.append(res)
            examples.extend([[variant, source, seed, target, e.id, " | ".join(e.answers[:3]), p[:400]]
                             for e, p in list(zip(exs, preds))[:tracker.n_examples]])
            log(f"[eval] {variant:<12} {method}/{source}/seed{seed} -> {target}: "
                f"em={res['em']:.3f} contain={res['contain']:.3f} len={res['len_chars']:.0f} ({time.time() - t0:.0f}s)")

    if ec.baseline:
        run_variant("baseline", "none", "-", -1)
    for kind in ec.text_baselines or []:
        run_variant(f"text:{kind}", "text", kind, -1, system_kind=kind)

    W = model.get_input_embeddings().weight
    allowed = allowed_token_mask(tok, W.shape[0])
    for r in runs:
        if r["method"] == "soft":
            P = torch.load(r["path"], map_location="cpu")["soft_prompt"].to(W.device)
            run_variant("continuous", "soft", r["source"], r["seed"], P)
            if ec.snap:
                _, Ps, _ = snap(P, W, allowed)
                run_variant("snapped", "soft", r["source"], r["seed"], Ps, only=ec.snap_targets)
        elif r["method"] == "lora":
            if all(("lora", "lora", r["source"], r["seed"], t) in done for t in targets):
                continue
            from peft import PeftModel
            pm = PeftModel.from_pretrained(model, r["path"])
            pm.eval()
            run_variant("lora", "lora", r["source"], r["seed"], m=pm)
            model = pm.unload()
    f.close()

    if tracker.active:
        cols = ["variant", "method", "source", "seed", "target", "n", *RESULT_METRICS]
        tracker.table("eval/results", cols, [[r.get(c) for c in cols] for r in results])
        tracker.table("eval/examples", ["variant", "source", "seed", "target", "id", "gold", "prediction"], examples)
        from .summarize import behaviour_table, load, matrices
        rows = load(str(out))
        tracker.text("eval/transfer_em", matrices(rows, "em"))
        tracker.text("eval/transfer_contain", matrices(rows, "contain"))
        beh = behaviour_table(rows)
        if beh:
            tracker.text("eval/behaviour", beh)
        tracker.finish()
    log(f"[eval] results in {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    evaluate(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
