"""Soft-prompt initialization strategies (Sec. 3.2)."""
from __future__ import annotations

from collections import Counter

import torch

from .data import Example
from .engine import allowed_token_mask
from .prompts import HELPFUL, TASK_TEXT, user_text

INITS = ["mean_embeds_answer", "mean_embeds_question", "topk", "random_vocab", "text", "task_text"]


def _kmeans(X: torch.Tensor, k: int, iters: int, gen: torch.Generator) -> torch.Tensor:
    if X.shape[0] <= k:
        idx = torch.randint(0, X.shape[0], (k,), generator=gen)
        return X[idx].clone()
    C = X[torch.randperm(X.shape[0], generator=gen)[:k]].clone()
    for _ in range(iters):
        assign = torch.cdist(X, C).argmin(1)
        for j in range(k):
            m = assign == j
            C[j] = X[m].mean(0) if m.any() else X[torch.randint(0, X.shape[0], (1,), generator=gen)].squeeze(0)
    return C


def _ids(tok, texts: list[str], cap: int) -> list[int]:
    out = []
    for t in texts:
        out += tok(t, add_special_tokens=False)["input_ids"]
        if len(out) >= cap:
            break
    return out[:cap]


def _cyclic(ids: list[int], L: int) -> list[int]:
    return [ids[i % len(ids)] for i in range(L)]


@torch.no_grad()
def init_soft_prompt(kind: str, L: int, model, tok, train: list[Example], task: str, seed: int,
                     max_tokens: int = 20000, kmeans_iters: int = 25) -> torch.Tensor:
    """Return a float32 [L, d] tensor on CPU."""
    W = model.get_input_embeddings().weight.detach().float().cpu()
    allowed = allowed_token_mask(tok, W.shape[0])
    gen = torch.Generator().manual_seed(seed)
    keep = lambda ids: [i for i in ids if 0 <= i < W.shape[0] and allowed[i]]

    if kind in ("mean_embeds_answer", "mean_embeds_question"):
        texts = [e.target for e in train] if kind.endswith("answer") else [user_text(e) for e in train]
        ids = keep(_ids(tok, texts, max_tokens))
        if not ids:
            raise ValueError(f"{kind}: no usable tokens in training data")
        return _kmeans(W[ids], L, kmeans_iters, gen)
    if kind == "topk":
        cnt = Counter(keep(_ids(tok, [user_text(e) + " " + e.target for e in train], max_tokens)))
        ids = [i for i, _ in cnt.most_common(L)]
        return W[_cyclic(ids, L)].clone()
    if kind == "random_vocab":
        pool = allowed.nonzero().squeeze(1)
        return W[pool[torch.randint(0, len(pool), (L,), generator=gen)]].clone()
    if kind in ("text", "task_text"):
        text = HELPFUL if kind == "text" else TASK_TEXT.get(task, TASK_TEXT["mixed"])
        return W[_cyclic(keep(_ids(tok, [text], 10_000)), L)].clone()
    raise ValueError(f"unknown init '{kind}'; choose from {INITS}")
