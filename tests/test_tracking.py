"""W&B tracking, checked against an in-memory stand-in for the `wandb` module (no network)."""
import sys
import types

from conftest import tiny_cfg
from ssp.evaluate import evaluate
from ssp.train import train_one


class FakeRun:
    def __init__(self, **kw):
        self.kw, self.logs, self.summary, self.finished = kw, [], {}, False

    def log(self, data, step=None):
        self.logs.append((step, data))

    def finish(self):
        self.finished = True

    def keys(self):
        return {k for _, d in self.logs for k in d}


def install_fake_wandb(monkeypatch):
    runs = []
    mod = types.ModuleType("wandb")
    mod.init = lambda **kw: runs.append(FakeRun(**kw)) or runs[-1]
    mod.Table = lambda columns, data: {"columns": columns, "data": data}
    mod.Html = lambda html: {"html": html}
    monkeypatch.setitem(sys.modules, "wandb", mod)
    return runs


def test_tracking_off_by_default(tmp_path, tiny, monkeypatch):
    runs = install_fake_wandb(monkeypatch)
    model, tok = tiny
    train_one(tiny_cfg(tmp_path, iterations=2, val_every=2), "toy_qa", 0, model, tok, log=lambda *_: None)
    assert runs == []


def test_train_and_eval_runs_are_logged(tmp_path, tiny, monkeypatch):
    runs = install_fake_wandb(monkeypatch)
    model, tok = tiny
    cfg = tiny_cfg(tmp_path, iterations=4, val_every=2, attention_logging=True)
    cfg.wandb.enabled = True
    cfg.wandb.tags = ["test"]
    cfg.eval.targets = ["toy_qa", "toy_refusal"]
    train_one(cfg, "toy_qa", 0, model, tok, log=lambda *_: None)
    evaluate(cfg, model, tok, log=lambda *_: None)

    train, ev = runs
    assert train.kw["job_type"] == "train" and train.kw["group"] == "t" and train.kw["name"] == "t/soft/toy_qa/s0"
    assert train.kw["config"]["source"] == "toy_qa" and train.kw["tags"] == ["test"]
    keys = train.keys()
    assert {"train/loss", "val/f1", "val/em", "val/contain", "snap/gap", "snap/manifold_cos",
            "attn/p0", "val/examples", "snap/tokens", "sys/peak_mem_gb"} <= keys
    assert sorted({s for s, d in train.logs if "train/loss" in d}) == [1, 2, 3, 4]
    assert train.summary["best_it"] in (0, 2, 4) and "trainable_params" in train.summary and train.finished

    assert ev.kw["job_type"] == "eval"
    assert {"eval/results", "eval/examples", "eval/transfer_em", "eval/behaviour"} <= ev.keys()
    table = next(d["eval/results"] for _, d in ev.logs if "eval/results" in d)
    variants = {row[0] for row in table["data"]}
    assert {"baseline", "continuous", "snapped"} <= variants and ev.finished


def test_missing_wandb_is_harmless(tmp_path, tiny, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)  # import wandb -> ImportError
    model, tok = tiny
    cfg = tiny_cfg(tmp_path, iterations=2, val_every=2)
    cfg.wandb.enabled = True
    train_one(cfg, "toy_qa", 0, model, tok, log=lambda *_: None)
