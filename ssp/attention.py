"""Attention profiling (Sec. 3.4, Eq. 3) plus the controls a reviewer will ask for.

For each sample (batch 1, no padding) and layer l, with H heads and query set Q = every token after
the soft prompt (rest of template, question; answer when teacher-forced):

    alpha^l_i = 1/(H |Q|) sum_h sum_{t in Q} A^l[h, t, i]      for soft-prompt positions i

Reported: layer-averaged alpha_bar, share s = sum_i alpha_bar_i, p0 = alpha_bar_0 / s,
entropy H of alpha_bar / s, per-layer share s^l, and two controls:
  prefix_share - attention to template tokens *before* the soft prompt (is the sink there instead?)
  first_token_share - attention to absolute position 0 of the sequence
Requires the model to be loaded with attn_impl: eager.
"""
from __future__ import annotations

import math

import torch

from .engine import Encoded, build_inputs


@torch.no_grad()
def profile_one(model, item: Encoded, P: torch.Tensor) -> dict:
    x, mask, pos, _ = build_inputs(model, [item], P)
    out = model(inputs_embeds=x, attention_mask=mask, position_ids=pos, output_attentions=True)
    if out.attentions is None or out.attentions[0] is None:
        raise RuntimeError("no attentions returned; load the model with model.attn_impl=eager")
    L = P.shape[0]
    b = len(item.before)
    per_layer_alpha, prefix_share, first_share = [], [], []
    for A in out.attentions:
        A = A[0].float()                          # [H, T, T]
        q = slice(b + L, A.shape[1])
        per_layer_alpha.append(A[:, q, b:b + L].mean(dim=(0, 1)))
        prefix_share.append(A[:, q, :b].sum(-1).mean().item() if b else 0.0)
        first_share.append(A[:, q, 0].mean().item())
    alpha = torch.stack(per_layer_alpha)          # [layers, L]
    return {"alpha": alpha.cpu(), "prefix_share": prefix_share, "first_token_share": first_share}


def summarize_profiles(profiles: list[dict]) -> dict:
    alpha = torch.stack([p["alpha"] for p in profiles]).mean(0)   # [layers, L]
    abar = alpha.mean(0)
    s = abar.sum().item()
    norm = abar / max(s, 1e-12)
    H = -(norm * (norm + 1e-12).log()).sum().item()
    n_layers = alpha.shape[0]
    return {
        "s": s,
        "p0": norm[0].item(),
        "entropy": H,
        "entropy_max": math.log(alpha.shape[1]),
        "alpha_bar": abar.tolist(),
        "layer_share": alpha.sum(1).tolist(),
        "prefix_share": [sum(p["prefix_share"][l] for p in profiles) / len(profiles) for l in range(n_layers)],
        "first_token_share": [sum(p["first_token_share"][l] for p in profiles) / len(profiles) for l in range(n_layers)],
    }
