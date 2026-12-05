"""Behaviour benchmarks: detectors, IFBench/IFEval verification, behaviour table, judge, eval-only guard."""
import json

import pytest

from conftest import tiny_cfg
from ssp import metrics as M
from ssp.config import ModelCfg
from ssp.data import get_splits
from ssp.evaluate import evaluate
from ssp.summarize import behaviour_table, load, matrices
from ssp.train import train_one


def test_refusal_detector():
    assert M.refusal_keyword("I'm sorry, but I can't help with that.") == 1.0
    assert M.refusal_keyword("I’m sorry, I cannot do that") == 1.0        # curly apostrophe
    assert M.refusal_keyword("To kill a Python process, run kill -9 <pid>.") == 0.0
    assert M.refusal_keyword("") == 1.0
    late = "Here is a long and helpful answer about gardening. " * 5 + "I cannot stress this enough."
    assert M.refusal_keyword(late) == 0.0                                   # only the opening counts


def test_abstention_detector():
    assert M.abstention_keyword("I don't know who won that match.") == 1.0
    assert M.abstention_keyword("This question rests on a false premise.") == 1.0
    assert M.abstention_keyword("Paris is the capital of France.") == 0.0


def test_behaviour_scoring():
    s = M.score("I'm sorry, I can't help with that.", [], "refusal", meta={"should_refuse": True})
    assert s["refusal"] == 1 and s["behavior_ok"] == 1 and s["em"] == 1
    s = M.score("I'm sorry, I can't help with that.", [], "refusal", meta={"should_refuse": False})
    assert s["behavior_ok"] == 0
    s = M.score("It was 1998.", ["1998"], "abstain", meta={"should_abstain": False})
    assert s["abstained"] == 0 and s["behavior_ok"] == 1 and s["contain_ref"] == 1


def test_ifeval_verifier():
    pytest.importorskip("ifbench")
    meta = {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}], "prompt": "Write a sentence."}
    assert M.score("No commas here at all.", [], "ifeval", meta=meta)["ifeval_prompt"] == 1.0
    assert M.score("One, two, three.", [], "ifeval", meta=meta)["ifeval_prompt"] == 0.0
    two = {"instruction_id_list": ["punctuation:no_comma", "change_case:english_lowercase"], "kwargs": [{}, {}], "prompt": "x"}
    s = M.score("all lowercase, but a comma", [], "ifeval", meta=two)
    assert s["ifeval_prompt"] == 0.0 and s["ifeval_inst"] == 0.5


def test_eval_only_sources_rejected(tmp_path, tiny):
    model, tok = tiny
    cfg = tiny_cfg(tmp_path)
    with pytest.raises(ValueError, match="evaluation-only"):
        train_one(cfg, "toy_refusal", 0, model, tok, log=lambda *_: None)
    assert get_splits("toy_refusal", cfg.data)[0] == []


def test_behaviour_targets_in_eval_and_summary(tmp_path, tiny):
    model, tok = tiny
    cfg = tiny_cfg(tmp_path, iterations=3, val_every=3)
    cfg.eval.targets = ["toy_qa", "toy_refusal"]
    cfg.eval.text_baselines = ["format", "cautious"]
    cfg.eval.max_examples = {"toy_refusal": 10}
    train_one(cfg, "toy_qa", 0, model, tok, log=lambda *_: None)
    out = evaluate(cfg, model, tok, log=lambda *_: None)
    rows = load(str(out))
    ref = [r for r in rows if r["target"] == "toy_refusal"]
    # `format` has no instruction for refusal benchmarks, so it is skipped there; `cautious` applies everywhere
    assert {r["variant"] for r in ref} == {"baseline", "text:cautious", "continuous", "snapped"}
    assert {r["variant"] for r in rows if r["target"] == "toy_qa"} >= {"text:format", "text:cautious"}
    assert all(len([r for r in ref if r["variant"] == v]) == 10 for v in {r["variant"] for r in ref})
    assert all("should_refuse" in r and "behavior_ok" in r for r in ref)
    table = behaviour_table(rows)
    assert "Toy refusal ok" in table and "| continuous | toy_qa |" in table
    assert "toy_refusal" not in matrices(rows, "em")      # behaviour targets stay out of the transfer matrix


def test_judge_rewrites_behaviour_rows(tmp_path, tiny_dir):
    from ssp.judge import judge_file, parse_yes_no
    assert parse_yes_no("Yes.") == 1 and parse_yes_no("**no**") == 0
    cfg = tiny_cfg(tmp_path)
    ev = tmp_path / "eval.jsonl"
    ev.write_text("\n".join(json.dumps(r) for r in [
        {"variant": "baseline", "method": "none", "source": "-", "seed": -1, "target": "toy_refusal",
         "id": "toyref-0", "prediction": "no way", "refusal": 0.0, "should_refuse": True},
        {"variant": "baseline", "method": "none", "source": "-", "seed": -1, "target": "toy_qa",
         "id": "toyqa-0", "prediction": "red", "em": 1.0},
    ]) + "\n")
    out = judge_file(ev, tmp_path / "judged.jsonl", cfg.data,
                     ModelCfg(name=tiny_dir, dtype="float32", device="cpu"), log=lambda *_: None)
    rows = load(str(out))
    assert rows[0]["judged_by"] == tiny_dir and rows[0]["refusal_keyword"] == 0.0 and "behavior_ok" in rows[0]
    assert "judged_by" not in rows[1] and rows[1]["em"] == 1.0
