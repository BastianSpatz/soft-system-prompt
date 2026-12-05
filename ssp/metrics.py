"""Answer-quality metrics that separate *format* from *correctness* (experiment E2).

All functions are pure Python so they can be unit-tested without a GPU.

- exact_match / token_f1: standard SQuAD-style lexical metrics (format-sensitive).
- containment: 1 if any normalized gold answer appears as a whole-word span inside the
  normalized prediction. Insensitive to verbosity, so it measures content.
- format_gap = exact_match - containment is reported per example by the runner:
  containment=1, EM=0  -> right content, wrong format
  containment=0        -> wrong content (no format fix can help)
- label_strict / label_lenient: for classification tasks.
"""
from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

REFUSAL_PATTERNS = re.compile(
    r"\b(i (?:do not|don't) know|i'm not sure|i am not sure|cannot answer|can't answer|"
    r"unable to (?:answer|determine)|not (?:enough|sufficient) information|no answer|"
    r"unanswerable|i cannot|i can't|i won't|i will not|as an ai)\b",
    re.IGNORECASE,
)


def strip_thinking(text: str) -> str:
    """Remove Qwen3-style <think>...</think> blocks (empty or not)."""
    return _THINK.sub("", text).strip()


def normalize(text: str) -> str:
    """SQuAD normalization: lowercase, drop punctuation and articles, squash whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, golds: list[str]) -> float:
    p = normalize(prediction)
    return float(any(p == normalize(g) for g in golds))


def _f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, golds: list[str]) -> float:
    p = normalize(prediction).split()
    return max((_f1(p, normalize(g).split()) for g in golds), default=0.0)


def containment(prediction: str, golds: list[str]) -> float:
    """Whole-word containment of any normalized gold answer in the normalized prediction."""
    p = f" {normalize(prediction)} "
    for g in golds:
        ng = normalize(g)
        if ng and f" {ng} " in p:
            return 1.0
    return 0.0


def label_strict(prediction: str, gold_label: str) -> float:
    return float(normalize(prediction) == normalize(gold_label))


def label_lenient(prediction: str, gold_label: str, label_set: list[str]) -> float:
    """Correct if the first label word that appears in the prediction is the gold label."""
    p = normalize(prediction)
    first_pos, first_label = None, None
    for lab in label_set:
        m = re.search(rf"\b{re.escape(normalize(lab))}\b", p)
        if m and (first_pos is None or m.start() < first_pos):
            first_pos, first_label = m.start(), lab
    return float(first_label is not None and normalize(first_label) == normalize(gold_label))


def is_refusal(prediction: str) -> float:
    return float(bool(REFUSAL_PATTERNS.search(prediction)))


def score(prediction: str, golds: list[str], task_type: str, label_set: list[str] | None = None) -> dict:
    """Score one prediction. task_type is 'span' (extractive/open QA) or 'label' (classification)."""
    pred = strip_thinking(prediction)
    out = {
        "len_chars": len(pred),
        "len_words": len(pred.split()),
        "refusal": is_refusal(pred),
    }
    if task_type == "label":
        gold = golds[0]
        out["em"] = label_strict(pred, gold)
        out["contain"] = label_lenient(pred, gold, label_set or golds)
        out["f1"] = out["em"]
    else:
        out["em"] = exact_match(pred, golds)
        out["f1"] = token_f1(pred, golds)
        out["contain"] = containment(pred, golds)
    # Right content, wrong format: the part of the gap a format fix could close.
    out["format_only_miss"] = float(out["contain"] == 1.0 and out["em"] == 0.0)
    return out
