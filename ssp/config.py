"""Experiment configuration: nested dataclasses loaded from YAML, with `--set a.b=value` overrides."""
from __future__ import annotations

import ast
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelCfg:
    name: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"          # bfloat16 | float16 | float32
    load_in_4bit: bool = False        # bitsandbytes NF4 frozen backbone (fits bigger models on small GPUs)
    attn_impl: str = "sdpa"           # sdpa | eager (eager is required for attention profiling)
    thinking: bool = False            # Qwen3 enable_thinking
    placement: str = "system"         # system | user | prefix: where the soft prompt sits
    device: str = "auto"              # auto | cuda | cpu


@dataclass
class TrainCfg:
    method: str = "soft"              # soft | lora
    prompt_length: int = 16
    init: str = "mean_embeds_answer"  # mean_embeds_answer | mean_embeds_question | topk | random_vocab | text | task_text
    lr: float = 1e-3
    weight_decay: float = 0.0
    iterations: int = 150
    accum: int = 50                   # micro-batches per iteration
    micro_batch: int = 4
    val_every: int = 25
    select_metric: str = "f1"         # f1 | em | contain | bertscore
    patience: int | None = None       # validations without improvement before stopping (None = run all)
    max_seq_len: int = 1024           # training examples longer than this are skipped
    max_answer_tokens: int = 64
    grad_checkpointing: bool = False
    snap_validation: bool = True
    attention_logging: bool = False
    attn_samples: int = 16
    lora_r: int = 8
    lora_alpha: int = 16
    lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])


@dataclass
class DataCfg:
    n_train: int | None = None        # cap on training examples per source (None = all)
    n_val: int = 100
    n_test: int = 1000
    data_seed: int = 0                # fixes the train/val/test carving; independent of training seeds


@dataclass
class EvalCfg:
    targets: list[str] = field(default_factory=lambda: ["squad", "bioasq", "drop", "triviaqa", "mnli", "sst2"])
    batch_size: int = 16
    max_new_tokens: int = 128
    bertscore: bool = False
    snap: bool = True
    snap_targets: list[str] | None = None   # evaluate the snapped prompt only on these (None = all targets)
    baseline: bool = True
    text_baselines: list[str] = field(default_factory=list)  # helpful | task_text | format | cautious
    max_examples: dict[str, int] = field(default_factory=dict)       # per-target cap, e.g. {abstention: 500}
    max_new_tokens_by_target: dict[str, int] = field(default_factory=dict)  # overrides data.TASK_MAX_NEW_TOKENS


@dataclass
class WandbCfg:
    enabled: bool = False
    project: str = "soft-system-prompt"
    entity: str | None = None
    mode: str = "online"              # online | offline | disabled
    tags: list[str] = field(default_factory=list)
    log_examples: int = 8             # example predictions logged per validation / per eval group


@dataclass
class Config:
    name: str = "experiment"
    out_dir: str = "runs"
    sources: list[str] = field(default_factory=lambda: ["squad"])
    seeds: list[int] = field(default_factory=lambda: [0])
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    data: DataCfg = field(default_factory=DataCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    wandb: WandbCfg = field(default_factory=WandbCfg)


def _build(cls, d: dict):
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for k, v in (d or {}).items():
        if k not in fields:
            raise KeyError(f"unknown config key '{k}' for {cls.__name__}")
        ftype = fields[k].type
        sub = {"ModelCfg": ModelCfg, "TrainCfg": TrainCfg, "DataCfg": DataCfg, "EvalCfg": EvalCfg,
               "WandbCfg": WandbCfg}.get(
            ftype if isinstance(ftype, str) else getattr(ftype, "__name__", ""))
        kwargs[k] = _build(sub, v) if sub else v
    return cls(**kwargs)


def _parse_value(s: str) -> Any:
    if s.lower() in ("none", "null"):
        return None
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        if not _:
            raise ValueError(f"override must be key=value, got '{ov}'")
        obj = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        if not hasattr(obj, parts[-1]):
            raise KeyError(f"unknown config key '{key}'")
        setattr(obj, parts[-1], _parse_value(val))
    return cfg


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_yaml(path: str) -> dict:
    """Read a config; a top-level `base: other.yaml` (relative to this file) is loaded first and
    this file's keys are merged over it, recursively."""
    p = Path(path)
    raw = yaml.safe_load(open(p)) or {}
    base = raw.pop("base", None)
    if base:
        raw = _deep_merge(read_yaml(str(p.parent / base)), raw)
    return raw


def load_config(path: str | None, overrides: list[str] | None = None) -> Config:
    raw = read_yaml(path) if path else {}
    return apply_overrides(_build(Config, raw), overrides or [])


def to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)
