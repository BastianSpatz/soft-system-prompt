"""Datasets: deterministic train / val / test splits for every source in the paper.

Every task returns Example objects. `get_splits(task, cfg.data)` carves train/val/test with a
fixed data seed, so all methods, seeds and machines see exactly the same examples.

Two synthetic tasks (toy_qa, toy_cls) need no downloads; they are used by the tests and by
`--smoke` runs to check the pipeline before spending GPU time on real data.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

SST2_LABELS = ["negative", "positive"]
MNLI_LABELS = ["entailment", "neutral", "contradiction"]
MIXED_SOURCES = ["squad", "bioasq", "drop", "triviaqa", "mnli", "sst2"]


@dataclass
class Example:
    id: str
    task: str
    task_type: str                    # span | label | gen
    fields: dict
    answers: list[str]
    label_set: list[str] | None = None
    meta: dict = field(default_factory=dict)

    @property
    def target(self) -> str:
        """The teacher-forced training target."""
        return self.answers[0]


TASK_TYPE = {
    "squad": "span", "bioasq": "span", "drop": "span", "triviaqa": "span", "squad_v2": "span",
    "gsm8k": "span", "xsum": "gen", "mnli": "label", "sst2": "label",
    "toy_qa": "span", "toy_cls": "label",
}


# ---------------------------------------------------------------- loaders (return train_pool, test_pool)

def _hf(path, config=None, split=None):
    from datasets import load_dataset
    return load_dataset(path, config, split=split)


def _squad():
    def conv(r):
        golds = list(dict.fromkeys(r["answers"]["text"]))
        return Example(r["id"], "squad", "span", {"context": r["context"], "question": r["question"]}, golds)
    return [conv(r) for r in _hf("rajpurkar/squad", split="train")], \
           [conv(r) for r in _hf("rajpurkar/squad", split="validation")]


def _squad_v2():
    def conv(r):
        golds = list(dict.fromkeys(r["answers"]["text"])) or ["unanswerable"]
        return Example(r["id"], "squad_v2", "span", {"context": r["context"], "question": r["question"]}, golds,
                       meta={"answerable": bool(r["answers"]["text"])})
    return [conv(r) for r in _hf("rajpurkar/squad_v2", split="train")], \
           [conv(r) for r in _hf("rajpurkar/squad_v2", split="validation")]


def _bioasq():
    # BioASQ exists only in MRQA's out-of-domain test split: one pool, carved into train/val/test.
    ds = _hf("mrqa-workshop/mrqa", split="test").filter(lambda r: r["subset"] == "BioASQ")
    pool = [Example(r["qid"], "bioasq", "span", {"context": r["context"], "question": r["question"]},
                    list(dict.fromkeys(r["answers"]))) for r in ds]
    return pool, None


def _drop():
    def conv(r):
        golds = list(dict.fromkeys(r["answers_spans"]["spans"]))
        return Example(r["query_id"], "drop", "span", {"context": r["passage"], "question": r["question"]}, golds)
    return [conv(r) for r in _hf("ucinlp/drop", split="train")], \
           [conv(r) for r in _hf("ucinlp/drop", split="validation")]


def _triviaqa():
    def conv(r):
        a = r["answer"]
        golds = list(dict.fromkeys([a["value"], *a.get("aliases", [])]))
        return Example(r["question_id"], "triviaqa", "span", {"question": r["question"]}, golds)
    return [conv(r) for r in _hf("mandarjoshi/trivia_qa", "rc.nocontext", "train")], \
           [conv(r) for r in _hf("mandarjoshi/trivia_qa", "rc.nocontext", "validation")]


def _glue(name, labels, test_split, text_fields):
    def conv(r):
        return Example(f"{name}-{r['idx']}", name, "label", {k: r[k] for k in text_fields},
                       [labels[r["label"]]], labels)
    return [conv(r) for r in _hf("nyu-mll/glue", name, "train")], \
           [conv(r) for r in _hf("nyu-mll/glue", name, test_split)]


def _gsm8k():
    def conv(i, r, split):
        final = r["answer"].split("####")[-1].strip().replace(",", "")
        return Example(f"gsm8k-{split}-{i}", "gsm8k", "span", {"question": r["question"]}, [final],
                       meta={"rationale": r["answer"]})
    tr = _hf("openai/gsm8k", "main", "train")
    te = _hf("openai/gsm8k", "main", "test")
    return [conv(i, r, "train") for i, r in enumerate(tr)], [conv(i, r, "test") for i, r in enumerate(te)]


def _xsum():
    def conv(r):
        return Example(r["id"], "xsum", "gen", {"document": r["document"]}, [r["summary"]])
    return [conv(r) for r in _hf("EdinburghNLP/xsum", split="train")], \
           [conv(r) for r in _hf("EdinburghNLP/xsum", split="test")]


_COLORS = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"]
_NAMES = ["anna", "boris", "chen", "dara", "emil", "fatima", "goran", "hana", "ivan", "jana"]
_OBJECTS = ["car", "house", "boat", "bike", "hat", "door", "lamp", "cup"]


def _toy_qa(n=600):
    rng = random.Random(1234)
    out = []
    for i in range(n):
        name, obj, col = rng.choice(_NAMES), rng.choice(_OBJECTS), rng.choice(_COLORS)
        ctx = f"the {obj} of {name} is {col} and it is old"
        out.append(Example(f"toyqa-{i}", "toy_qa", "span",
                           {"context": ctx, "question": f"what color is the {obj} of {name}"}, [col]))
    return out, None


def _toy_cls(n=600):
    rng = random.Random(4321)
    pos, neg = ["great", "lovely", "good", "fine"], ["bad", "awful", "poor", "dull"]
    out = []
    for i in range(n):
        lab = rng.randrange(2)
        w = rng.choice(pos if lab else neg)
        out.append(Example(f"toycls-{i}", "toy_cls", "label", {"sentence": f"the film was {w}"},
                           [SST2_LABELS[lab]], SST2_LABELS))
    return out, None


LOADERS = {
    "squad": _squad, "squad_v2": _squad_v2, "bioasq": _bioasq, "drop": _drop, "triviaqa": _triviaqa,
    "mnli": lambda: _glue("mnli", MNLI_LABELS, "validation_matched", ["premise", "hypothesis"]),
    "sst2": lambda: _glue("sst2", SST2_LABELS, "validation", ["sentence"]),
    "gsm8k": _gsm8k, "xsum": _xsum, "toy_qa": _toy_qa, "toy_cls": _toy_cls,
}
TASKS = sorted([*LOADERS, "mixed"])


# ---------------------------------------------------------------- splitting

_CACHE: dict[tuple, tuple] = {}


def get_splits(task: str, data_cfg, *, need_train: bool = True) -> tuple[list[Example], list[Example], list[Example]]:
    """Return (train, val, test). val is carved from the training pool; test from the eval split
    (or from the single pool when a dataset has only one split, e.g. BioASQ)."""
    key = (task, data_cfg.n_train, data_cfg.n_val, data_cfg.n_test, data_cfg.data_seed)
    if key in _CACHE:
        return _CACHE[key]
    if task == "mixed":
        res = _mixed(data_cfg)
    else:
        train_pool, test_pool = LOADERS[task]()
        rng = random.Random(f"{task}-{data_cfg.data_seed}")
        train_pool = list(train_pool)
        rng.shuffle(train_pool)
        if test_pool is None:  # single pool: test first, then val, then train
            test, rest = train_pool[:data_cfg.n_test], train_pool[data_cfg.n_test:]
        else:
            test_pool = list(test_pool)
            rng.shuffle(test_pool)
            test, rest = test_pool[:data_cfg.n_test], train_pool
        val, train = rest[:data_cfg.n_val], rest[data_cfg.n_val:]
        if data_cfg.n_train is not None:
            train = train[:data_cfg.n_train]
        res = (train, val, test)
    _CACHE[key] = res
    return res


def _mixed(data_cfg):
    """Pooled source: equal share of each of the six single-task sources, shuffled together."""
    k = len(MIXED_SOURCES)
    train, val, test = [], [], []
    for s in MIXED_SOURCES:
        tr, va, te = get_splits(s, data_cfg)
        n_tr = None if data_cfg.n_train is None else data_cfg.n_train // k
        train += tr[:n_tr] if n_tr is not None else tr
        val += va[: max(1, data_cfg.n_val // k)]
        test += te[: max(1, data_cfg.n_test // k)]
    if data_cfg.n_train is None:  # balance to the smallest source so no task dominates
        by = {s: [e for e in train if e.task == s] for s in MIXED_SOURCES}
        m = min(len(v) for v in by.values())
        train = [e for s in MIXED_SOURCES for e in by[s][:m]]
    rng = random.Random(f"mixed-{data_cfg.data_seed}")
    for lst in (train, val, test):
        rng.shuffle(lst)
    return train, val, test
