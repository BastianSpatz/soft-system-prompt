"""Evaluate every finished run of an experiment on every target -> cross-dataset transfer matrix.

    python -m ssp.evaluate --config configs/rtx3070.yaml

Variants written to <out_dir>/<name>/eval.jsonl (one line per example):
    baseline        no system prompt (the frozen model as shipped)
    text:<kind>     E1 hand-written system prompts (eval.text_baselines: helpful | task_text | format)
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

from .config import Config, load_config
from .data import get_splits
from .engine import PromptBuilder, allowed_token_mask, generate, load_model, snap
from .prompts import FORMAT, HELPFUL, TASK_TEXT
from .scoring import mean, score_all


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


def _system_text(kind: str, task: str) -> str:
    return {"helpful": HELPFUL, "task_text": TASK_TEXT.get(task, ""), "format": FORMAT.get(task, "")}[kind]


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
    targets = {t: get_splits(t, cfg.data)[2] for t in cfg.eval.targets}
    ec = cfg.eval
    f = open(out, "a")

    def run_variant(variant, method, source, seed, P=None, system_kind=None, m=None):
        m = m or model
        for target, exs in targets.items():
            key = (variant, method, source, seed, target)
            if key in done:
                continue
            t0 = time.time()
            system = _system_text(system_kind, target) if system_kind else None
            preds = generate(m, builder, exs, P, ec.batch_size, ec.max_new_tokens, system=system)
            rows = score_all(preds, exs, ec.bertscore)
            for e, p, r in zip(exs, preds, rows):
                f.write(json.dumps({"variant": variant, "method": method, "source": source, "seed": seed,
                                    "target": target, "id": e.id, "prediction": p, "golds": e.answers[:5],
                                    **r}) + "\n")
            f.flush()
            done.add(key)
            log(f"[eval] {variant:<10} {method}/{source}/seed{seed} -> {target}: "
                f"em={mean(rows, 'em'):.3f} contain={mean(rows, 'contain'):.3f} "
                f"len={mean(rows, 'len_chars'):.0f} ({time.time() - t0:.0f}s)")

    if ec.baseline:
        run_variant("baseline", "none", "-", -1)
    for kind in getattr(ec, "text_baselines", []) or []:
        run_variant(f"text:{kind}", "text", kind, -1, system_kind=kind)

    W = model.get_input_embeddings().weight
    allowed = allowed_token_mask(tok, W.shape[0])
    for r in runs:
        if r["method"] == "soft":
            P = torch.load(r["path"], map_location="cpu")["soft_prompt"].to(W.device)
            run_variant("continuous", "soft", r["source"], r["seed"], P)
            if ec.snap:
                _, Ps, _ = snap(P, W, allowed)
                run_variant("snapped", "soft", r["source"], r["seed"], Ps)
        elif r["method"] == "lora":
            if all(("lora", "lora", r["source"], r["seed"], t) in done for t in targets):
                continue
            from peft import PeftModel
            pm = PeftModel.from_pretrained(model, r["path"])
            pm.eval()
            run_variant("lora", "lora", r["source"], r["seed"], m=pm)
            model = pm.unload()
    f.close()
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
