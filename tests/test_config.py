from pathlib import Path

import pytest

from ssp.config import load_config
from ssp.data import TASKS
from ssp.prompts import FORMAT, USER_TEMPLATES
from ssp.softprompt import INITS

CONFIGS = sorted(Path(__file__).parent.parent.glob("configs/*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_config_is_valid(path):
    cfg = load_config(str(path))
    for t in [*cfg.sources, *cfg.eval.targets]:
        assert t in TASKS, t
        assert t == "mixed" or t in USER_TEMPLATES
    assert cfg.train.method in ("soft", "lora") and cfg.train.init in INITS
    assert cfg.train.select_metric in ("f1", "em", "contain", "bertscore")
    for kind in cfg.eval.text_baselines:
        assert kind in ("helpful", "task_text", "format")
    assert all(t in FORMAT for t in cfg.eval.targets if t != "mixed")


def test_overrides():
    cfg = load_config(str(CONFIGS[0]), ["sources=['squad']", "seeds=[0, 1]", "train.lr=0.01",
                                        "model.name=Qwen/Qwen3-8B", "train.patience=None"])
    assert cfg.sources == ["squad"] and cfg.seeds == [0, 1] and cfg.train.lr == 0.01
    assert cfg.model.name == "Qwen/Qwen3-8B" and cfg.train.patience is None
    with pytest.raises(KeyError):
        load_config(str(CONFIGS[0]), ["train.nope=1"])
