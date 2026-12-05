"""Thin, optional Weights & Biases wrapper.

Turned on with `wandb.enabled: true` in a config (or `--set wandb.enabled=true`). When it is off,
or `wandb` is not installed, every call is a no-op, so the rest of the code never checks.

What gets logged
  train run (one per source x seed, job_type=train, group=<experiment name>):
    train/loss every iteration; val/* (em, f1, contain, len_chars, selection metric), snap/* (score,
    gap, manifold cosine), attn/* (s, p0, entropy) at each validation; a table of example predictions
    and the snapped tokens; summary: best iteration/score, trainable params, storage, time, peak memory.
  eval run (one per `ssp.evaluate` / sweep, job_type=eval):
    a `results` table with one row per (variant, method, source, seed, target) and its metrics,
    an `examples` table, the behaviour table and the transfer matrices as text.
"""
from __future__ import annotations

import os


class Tracker:
    def __init__(self, wcfg, name: str, group: str, job_type: str, config: dict):
        self.run = None
        self.n_examples = getattr(wcfg, "log_examples", 8)
        if not getattr(wcfg, "enabled", False) or wcfg.mode == "disabled" or os.environ.get("WANDB_MODE") == "disabled":
            return
        try:
            import wandb
        except ImportError:
            print("[wandb] enabled in config but not installed (pip install wandb); tracking is off")
            return
        self.wandb = wandb
        try:
            self.run = wandb.init(project=wcfg.project, entity=wcfg.entity, name=name, group=group,
                                  job_type=job_type, config=config, tags=list(wcfg.tags), mode=wcfg.mode,
                                  reinit=True)
        except Exception as e:  # not logged in, no network, ...: keep training, just untracked
            print(f"[wandb] could not start a run ({e}); tracking is off. Run `wandb login` or set wandb.mode=offline")
            self.run = None

    @property
    def active(self) -> bool:
        return self.run is not None

    def log(self, data: dict, step: int | None = None):
        if self.run is not None:
            self.run.log({k: v for k, v in data.items() if v is not None}, step=step)

    def table(self, key: str, columns: list[str], rows: list[list], step: int | None = None):
        if self.run is not None and rows:
            self.run.log({key: self.wandb.Table(columns=columns, data=rows)}, step=step)

    def text(self, key: str, text: str):
        if self.run is not None:
            self.run.log({key: self.wandb.Html(f"<pre>{_escape(text)}</pre>")})

    def summary(self, data: dict):
        if self.run is not None:
            for k, v in data.items():
                self.run.summary[k] = v

    def finish(self):
        if self.run is not None:
            self.run.finish()
            self.run = None


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
