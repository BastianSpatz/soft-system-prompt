"""Run a whole experiment: train every (source, seed) in the config, then evaluate and summarize.

    python -m ssp.sweep --config configs/3070/qwen3-0.6b.yaml
    python -m ssp.sweep --config configs/a40/transfer.yaml --set seeds=[0] sources=['squad']
    python -m ssp.sweep --config configs/a40/transfer.yaml --only eval

The model is loaded once and reused. Finished runs (done.json) and finished evaluations are
skipped, so an interrupted sweep resumes where it stopped.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from .config import load_config, to_dict
from .engine import load_model
from .evaluate import evaluate
from .summarize import behaviour_table, load, matrices
from .train import run_dir, train_one


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", choices=["train", "eval"], default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)

    root = Path(cfg.out_dir) / cfg.name
    root.mkdir(parents=True, exist_ok=True)
    log_f = open(root / "sweep.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    json.dump(to_dict(cfg), open(root / "config.resolved.json", "w"), indent=2)
    log(f"experiment {cfg.name}: model={cfg.model.name} method={cfg.train.method} "
        f"sources={cfg.sources} seeds={cfg.seeds} targets={cfg.eval.targets}")
    model, tok = load_model(cfg.model)

    if args.only != "eval":
        for source in cfg.sources:
            for seed in cfg.seeds:
                if (run_dir(cfg, source, seed) / "done.json").exists():
                    log(f"skip {source}/seed{seed} (done)")
                    continue
                meta = train_one(cfg, source, seed, model, tok, log)
                model = meta.pop("_model")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if args.only != "train":
        out = evaluate(cfg, model, tok, log=log)
        rows = load(str(out))
        parts = [matrices(rows, m) for m in (["em", "contain", "f1"] + (["bertscore"] if cfg.eval.bertscore else []))]
        parts.append(behaviour_table(rows))
        text = "\n\n".join(p for p in parts if p)
        (root / "summary.md").write_text(text + "\n")
        log("\n" + text)
        log(f"summary written to {root / 'summary.md'}")


if __name__ == "__main__":
    main()
