"""Score a list of predictions; optional rescaled BERTScore-F1 (the paper's primary metric)."""
from __future__ import annotations

from .data import Example
from .metrics import score, strip_thinking

_BS = None


def bertscore_f1(preds: list[str], refs: list[str], model_type: str = "roberta-large") -> list[float]:
    """Baseline-rescaled BERTScore-F1 (r' = (r - b) / (1 - b)), as in Sec. 4.1."""
    global _BS
    try:
        from bert_score import BERTScorer
    except ImportError as e:
        raise ImportError("pip install bert-score  (needed for eval.bertscore / select_metric=bertscore)") from e
    if _BS is None:
        _BS = BERTScorer(model_type=model_type, lang="en", rescale_with_baseline=True)
    _, _, f1 = _BS.score([strip_thinking(p) for p in preds], refs)
    return f1.tolist()


def score_all(preds: list[str], examples: list[Example], bertscore: bool = False) -> list[dict]:
    rows = [score(p, e.answers, e.task_type, e.label_set) for p, e in zip(preds, examples)]
    if bertscore and preds:
        for r, f in zip(rows, bertscore_f1(preds, [e.answers[0] for e in examples])):
            r["bertscore"] = f
    return rows


def mean(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if key in r]
    return sum(vals) / len(vals) if vals else float("nan")
