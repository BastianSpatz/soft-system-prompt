import json

import torch
import yaml

from conftest import tiny_cfg
from ssp import sweep
from ssp.data import get_splits
from ssp.engine import PromptBuilder, answer_loss, encode
from ssp.evaluate import evaluate
from ssp.summarize import load, matrices
from ssp.train import run_dir, train_one


def test_splits_are_deterministic_and_disjoint(tmp_path):
    cfg = tiny_cfg(tmp_path)
    tr, va, te = get_splits("toy_qa", cfg.data)
    ids = [e.id for e in tr], [e.id for e in va], [e.id for e in te]
    assert len(va) == 8 and len(te) == 8 and len(tr) == 200
    assert not (set(ids[0]) & set(ids[1])) and not (set(ids[0]) & set(ids[2])) and not (set(ids[1]) & set(ids[2]))


def test_soft_prompt_training_lowers_loss(tmp_path, tiny):
    model, tok = tiny
    cfg = tiny_cfg(tmp_path, lr=0.05, iterations=12, attention_logging=True)
    tr, _, _ = get_splits("toy_qa", cfg.data)
    b = PromptBuilder(tok, "system")
    batch = [encode(b, e, True, True) for e in tr[:16]]

    meta = train_one(cfg, "toy_qa", 0, model, tok, log=lambda *_: None)
    d = run_dir(cfg, "toy_qa", 0)
    ckpt = torch.load(d / "prompt.pt")
    with torch.no_grad():  # teacher-forced loss on a fixed batch: trained prompt must beat its init
        l0 = answer_loss(model, batch, ckpt["init"]).item()
        l1 = answer_loss(model, batch, ckpt["last"]).item()
    assert l1 < l0, (l0, l1)
    hist = [json.loads(l) for l in open(d / "history.jsonl")]
    assert hist[0]["it"] == 0 and hist[-1]["it"] == 12
    assert "snap_gap" in hist[-1] and "attention" in hist[-1] and len(hist[-1]["snap_tokens"]) == 16
    att = hist[-1]["attention"]
    assert 0 < att["s"] <= 1 and 0 <= att["p0"] <= 1 and len(att["layer_share"]) == 2
    assert meta["trainable_params"] == 16 * 32 and (d / "done.json").exists()


def test_lora_training_restores_base_model(tmp_path, tiny):
    model, tok = tiny
    cfg = tiny_cfg(tmp_path, method="lora", iterations=3, val_every=3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    meta = train_one(cfg, "toy_qa", 0, model, tok, log=lambda *_: None)
    base = meta["_model"]
    assert (run_dir(cfg, "toy_qa", 0) / "adapter" / "adapter_config.json").exists()
    after = base.state_dict()
    assert set(before) == set(after) and all(torch.equal(before[k], after[k]) for k in before)
    assert meta["trainable_params"] > 16 * 32


def test_evaluate_and_summarize(tmp_path, tiny):
    model, tok = tiny
    cfg = tiny_cfg(tmp_path, iterations=3, val_every=3)
    cfg.eval.text_baselines = ["format"]
    train_one(cfg, "toy_qa", 0, model, tok, log=lambda *_: None)
    out = evaluate(cfg, model, tok, log=lambda *_: None)
    rows = load(str(out))
    variants = {r["variant"] for r in rows}
    assert variants == {"baseline", "text:format", "continuous", "snapped"}
    assert len(rows) == 4 * 2 * 8
    n = len(rows)
    evaluate(cfg, model, tok, log=lambda *_: None)            # resume: nothing re-done
    assert len(load(str(out))) == n
    table = matrices(rows, "em")
    assert "| continuous | toy_qa |" in table and "| snapped | toy_qa |" in table


def test_sweep_cli_from_yaml(tmp_path, tiny_dir):
    cfg = {
        "name": "cli", "out_dir": str(tmp_path / "runs"), "sources": ["toy_qa", "toy_cls"], "seeds": [0, 1],
        "model": {"name": tiny_dir, "dtype": "float32", "device": "cpu", "attn_impl": "eager"},
        "train": {"iterations": 2, "accum": 1, "micro_batch": 4, "val_every": 2, "max_seq_len": 128},
        "data": {"n_train": 50, "n_val": 4, "n_test": 4},
        "eval": {"targets": ["toy_qa", "toy_cls"], "batch_size": 4, "max_new_tokens": 3},
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    sweep.main(["--config", str(path)])
    root = tmp_path / "runs" / "cli"
    assert len(list(root.glob("soft/*/seed*/done.json"))) == 4
    assert (root / "summary.md").exists()
    sweep.main(["--config", str(path)])  # second call resumes: no retraining, no duplicate eval rows
    assert len(load(str(root / "eval.jsonl"))) == (1 + 4 * 2) * 2 * 4
