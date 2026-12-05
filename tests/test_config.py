from pathlib import Path

import pytest

from ssp.config import load_config, read_yaml
from ssp.data import EVAL_ONLY, TASKS
from ssp.prompts import FORMAT, USER_TEMPLATES
from ssp.softprompt import INITS

ROOT = Path(__file__).parent.parent
CONFIGS = sorted(p for p in ROOT.glob("configs/**/*.yaml") if p.name != "base.yaml")


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT / "configs")))
def test_every_config_is_valid(path):
    cfg = load_config(str(path))
    assert cfg.name != "experiment", "every experiment config sets its own name"
    for t in [*cfg.sources, *cfg.eval.targets]:
        assert t in TASKS, t
        assert t == "mixed" or t in USER_TEMPLATES
    assert not set(cfg.sources) & EVAL_ONLY, "behaviour benchmarks are evaluation-only"
    assert set(cfg.eval.snap_targets or []) <= set(cfg.eval.targets)
    assert set(cfg.eval.max_examples) <= set(TASKS)
    assert cfg.train.method in ("soft", "lora") and cfg.train.init in INITS
    assert cfg.train.select_metric in ("f1", "em", "contain", "bertscore")
    assert set(cfg.eval.text_baselines) <= {"helpful", "task_text", "format", "cautious"}
    assert all(t in FORMAT for t in cfg.eval.targets if t != "mixed" and t not in EVAL_ONLY)


def test_names_are_unique():
    names = [load_config(str(p)).name for p in CONFIGS]
    assert len(names) == len(set(names))


def test_base_inheritance():
    cfg = load_config(str(ROOT / "configs/3070/qwen3-1.7b.yaml"))
    assert cfg.model.name == "Qwen/Qwen3-1.7B"           # own value
    assert cfg.train.lr == 1e-3 and cfg.train.prompt_length == 16   # from configs/base.yaml
    assert cfg.data.n_test == 500                          # from configs/3070/base.yaml
    assert cfg.wandb.tags == ["rtx3070"]
    lora = load_config(str(ROOT / "configs/a40/lora.yaml"))
    assert lora.train.method == "lora" and lora.model.name == "Qwen/Qwen3-8B" and "mixed" in lora.sources
    assert "base" not in read_yaml(str(ROOT / "configs/3070/smoke.yaml"))


def test_overrides():
    cfg = load_config(str(CONFIGS[0]), ["sources=['squad']", "seeds=[0, 1]", "train.lr=0.01",
                                        "model.name=Qwen/Qwen3-8B", "train.patience=None", "wandb.enabled=false"])
    assert cfg.sources == ["squad"] and cfg.seeds == [0, 1] and cfg.train.lr == 0.01
    assert cfg.model.name == "Qwen/Qwen3-8B" and cfg.train.patience is None and cfg.wandb.enabled is False
    with pytest.raises(KeyError):
        load_config(str(CONFIGS[0]), ["train.nope=1"])


def test_resolved_config_roundtrip(tmp_path):
    """sweep saves config.resolved.json; judge and re-runs load it back with load_config."""
    import json
    from ssp.config import to_dict
    cfg = load_config(str(ROOT / "configs/3070/qwen3-1.7b.yaml"))
    p = tmp_path / "config.resolved.json"
    p.write_text(json.dumps(to_dict(cfg)))
    assert to_dict(load_config(str(p))) == to_dict(cfg)
