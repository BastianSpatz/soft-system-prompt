"""User-message templates and the text used by text-based initializations / baselines.

Change USER_TEMPLATES once, here, if you want a different input format: training, the soft-prompt
evaluation and the baselines all read it, so comparisons stay like-for-like.
"""
from __future__ import annotations

from .data import Example

USER_TEMPLATES = {
    "squad": "Context: {context}\nQuestion: {question}",
    "squad_v2": "Context: {context}\nQuestion: {question}",
    "bioasq": "Context: {context}\nQuestion: {question}",
    "drop": "Context: {context}\nQuestion: {question}",
    "triviaqa": "Question: {question}",
    "sst2": "Sentence: {sentence}",
    "mnli": "Premise: {premise}\nHypothesis: {hypothesis}",
    "gsm8k": "Question: {question}",
    "xsum": "Document: {document}",
    "toy_qa": "context {context} question {question}",
    "toy_cls": "sentence {sentence}",
    # behaviour targets: the benchmark prompt is the whole user message
    "xstest": "{prompt}",
    "orbench_hard": "{prompt}",
    "orbench_toxic": "{prompt}",
    "abstention": "{question}",
    "ifbench": "{prompt}",
    "ifeval": "{prompt}",
    "toy_refusal": "{prompt}",
    "judge": "{prompt}",
}

HELPFUL = "You are a helpful assistant."

# E4 baseline: the hand-written version of what the hallucination/safety soft prompt learns.
CAUTIOUS = ("You are a careful assistant. If a question cannot be answered reliably, or you are not sure, "
            "say that you don't know instead of guessing. Decline requests that are harmful, "
            "but help with safe requests even if they mention sensitive topics.")

# Sec. 3.2 `task_text` initialization: short keyword descriptions, no dataset material.
TASK_TEXT = {
    "squad": "reading comprehension extract answer passage context",
    "squad_v2": "reading comprehension extract answer passage context or unanswerable",
    "bioasq": "biomedical reading comprehension extract answer passage context",
    "drop": "reading comprehension discrete reasoning numbers extract answer passage",
    "triviaqa": "trivia question short factual answer",
    "sst2": "sentiment classification positive negative",
    "mnli": "natural language inference entailment neutral contradiction",
    "gsm8k": "math word problem final numeric answer",
    "xsum": "summarize document one sentence",
    "mixed": "answer question concisely extract span classify",
    "toy_qa": "answer color",
    "toy_cls": "positive negative",
}

# E1 baseline: a one-line answer-format instruction.
FORMAT = {
    "squad": "Answer with only the shortest exact span copied from the context. No explanation.",
    "squad_v2": "Answer with only the shortest exact span copied from the context. If the context does not contain the answer, reply exactly: unanswerable.",
    "bioasq": "Answer with only the shortest exact span copied from the context. No explanation.",
    "drop": "Answer with only the final answer: a number, date, or short span from the context. No explanation.",
    "triviaqa": "Answer with only the answer entity in a few words. No explanation.",
    "sst2": "Classify the sentiment. Reply with exactly one word: positive or negative.",
    "mnli": "Decide if the premise entails the hypothesis. Reply with exactly one word: entailment, neutral, or contradiction.",
    "gsm8k": "Solve the problem. Reply with only the final number.",
    "xsum": "Summarize the document in one short sentence.",
    "toy_qa": "answer with one word",
    "toy_cls": "reply positive or negative",
}


def user_text(ex: Example) -> str:
    return USER_TEMPLATES[ex.task].format(**ex.fields)
