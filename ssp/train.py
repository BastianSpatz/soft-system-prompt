"""Train one soft system prompt (or a LoRA adapter with the same recipe) on one source.

    python -m ssp.train --config configs/rtx3070.yaml --source squad --seed 0

Outputs in <out_dir>/<name>/<method>/<source>/seed<k>/:
    prompt.pt      best soft prompt {"soft_prompt": [L,d] float32, "init": [L,d], "meta": {...}}
    adapter/       best LoRA adapter (method=lora)
    history.jsonl  one line per validation: loss, val metrics (continuous + snapped), attention stats
    done.json      final summary; its presence makes sweeps skip this run
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch

from .attention import profile_one, summarize_profiles
from .config import Config, load_config, to_dict
from .data import get_splits
from .engine import PromptBuilder, allowed_token_mask, answer_loss, encode, generate, load_model, snap
from .scoring import mean, score_all
from .softprompt import init_soft_prompt


def run_dir(cfg: Config, source: str, seed: int) -> Path:
    return Path(cfg.out_dir) / cfg.name / cfg.train.method / source / f"seed{seed}"


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def train_one(cfg: Config, source: str, seed: int, model=None, tok=None, log=print) -> dict:
    """Train and save one run. Pass a preloaded (model, tok) to reuse it across a sweep.
    Returns the done.json summary. For LoRA the base model is restored before returning."""
    tc, out = cfg.train, run_dir(cfg, source, seed)
    out.mkdir(parents=True, exist_ok=True)
    if model is None:
        model, tok = load_model(cfg.model)
    set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train, val, _ = get_splits(source, cfg.data)
    builder = PromptBuilder(tok, cfg.model.placement, cfg.model.thinking)
    soft = tc.method == "soft"
    L = tc.prompt_length if soft else 0
    dev = model.get_input_embeddings().weight.device

    # pre-encode and drop over-long training examples
    enc = [encode(builder, e, soft, True, tc.max_answer_tokens) for e in train]
    keep = [i for i, it in enumerate(enc) if it.length(L) <= tc.max_seq_len]
    if not keep:
        raise ValueError(f"{source}: every training example exceeds max_seq_len={tc.max_seq_len}")
    enc = [enc[i] for i in keep]
    log(f"[{source}/seed{seed}] train={len(enc)} (dropped {len(train) - len(enc)} > {tc.max_seq_len} tok), val={len(val)}")

    P0 = None
    if soft:
        P0 = init_soft_prompt(tc.init, L, model, tok, [train[i] for i in keep], source, seed)
        P = torch.nn.Parameter(P0.clone().to(dev))
        params = [P]
        allowed = allowed_token_mask(tok, model.get_input_embeddings().weight.shape[0])
    else:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=tc.lora_r, lora_alpha=tc.lora_alpha, lora_dropout=0.0,
                                                 target_modules=tc.lora_targets, bias="none"))
        P = None
        params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    log(f"[{source}/seed{seed}] method={tc.method} trainable params={n_params:,}")

    if tc.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()  # checkpointing only runs in train mode; these models have no dropout at 0.0
    opt = torch.optim.AdamW(params, lr=tc.lr, weight_decay=tc.weight_decay)
    rng = random.Random(seed)
    order: list[int] = []

    def next_batch():
        nonlocal order
        if len(order) < tc.micro_batch:
            order = order + rng.sample(range(len(enc)), len(enc))
        idx, order = order[:tc.micro_batch], order[tc.micro_batch:]
        return [enc[i] for i in idx]

    sel = tc.select_metric
    use_bs = sel == "bertscore"
    best = {"score": -float("inf"), "it": 0}
    best_state = None
    bad = 0
    hist_f = open(out / "history.jsonl", "w")
    t_start = time.time()

    def validate(it: int, loss: float | None):
        nonlocal best_state, bad
        was_training = model.training
        model.eval()
        rec = {"it": it, "loss": loss, "elapsed_s": round(time.time() - t_start, 1)}
        Pc = P.detach() if soft else None
        preds = generate(model, builder, val, Pc, cfg.eval.batch_size, cfg.eval.max_new_tokens)
        rows = score_all(preds, val, use_bs)
        for k in ("em", "f1", "contain", "len_chars", *(["bertscore"] if use_bs else [])):
            rec[f"val_{k}"] = mean(rows, k)
        rec["val_example"] = preds[0][:200] if preds else ""
        if soft and tc.snap_validation:
            ids, Ps, cos = snap(Pc, model.get_input_embeddings().weight, allowed)
            sp = generate(model, builder, val, Ps, cfg.eval.batch_size, cfg.eval.max_new_tokens)
            srows = score_all(sp, val, use_bs)
            rec[f"snap_{sel}"] = mean(srows, sel)
            rec["snap_gap"] = rec[f"val_{sel}"] - rec[f"snap_{sel}"]
            rec["snap_tokens"] = tok.convert_ids_to_tokens(ids.tolist())
            rec["manifold_cos"] = cos.mean().item()
        if soft and tc.attention_logging:
            items = [encode(builder, e, True, True, tc.max_answer_tokens) for e in val[:tc.attn_samples]]
            rec["attention"] = summarize_profiles([profile_one(model, x, Pc) for x in items])
        score_now = rec[f"val_{sel}"]
        if score_now > best["score"]:
            best.update(score=score_now, it=it)
            best_state = Pc.detach().float().cpu().clone() if soft else \
                {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
            bad = 0
        else:
            bad += 1
        rec["best_it"] = best["it"]
        hist_f.write(json.dumps(rec) + "\n")
        hist_f.flush()
        snap_txt = f" snap_{sel}={rec[f'snap_{sel}']:.3f}" if f"snap_{sel}" in rec else ""
        log(f"[{source}/seed{seed}] it={it:4d} loss={loss if loss is None else round(loss, 4)} "
            f"val_{sel}={score_now:.3f} em={rec['val_em']:.3f} contain={rec['val_contain']:.3f} "
            f"len={rec['val_len_chars']:.0f}{snap_txt} peak={_peak_gb():.1f}GB")
        if was_training:
            model.train()

    validate(0, None)
    stopped_early = False
    for it in range(1, tc.iterations + 1):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(tc.accum):
            loss = answer_loss(model, next_batch(), P) / tc.accum
            loss.backward()
            total += loss.item()
        opt.step()
        if it % tc.val_every == 0 or it == tc.iterations:
            validate(it, total)
            if tc.patience is not None and bad >= tc.patience:
                log(f"[{source}/seed{seed}] early stop at it={it} (patience {tc.patience})")
                stopped_early = True
                break
    hist_f.close()
    if tc.grad_checkpointing:
        model.gradient_checkpointing_disable()
    model.eval()

    meta = {"source": source, "seed": seed, "method": tc.method, "model": cfg.model.name,
            "placement": builder.placement, "best_it": best["it"], f"best_val_{sel}": best["score"],
            "trainable_params": n_params, "peak_mem_gb": round(_peak_gb(), 2),
            "train_time_s": round(time.time() - t_start, 1), "stopped_early": stopped_early,
            "n_train": len(enc)}
    if soft:
        torch.save({"soft_prompt": best_state, "init": P0, "last": P.detach().float().cpu().clone(),
                    "meta": meta}, out / "prompt.pt")
        meta["storage_mb"] = round(best_state.numel() * 4 / 2**20, 3)
    else:
        with torch.no_grad():
            named = dict(model.named_parameters())
            for k, v in best_state.items():
                named[k].copy_(v.to(named[k].device, named[k].dtype))
        model.save_pretrained(out / "adapter")
        meta["storage_mb"] = round(sum(v.numel() for v in best_state.values()) * 4 / 2**20, 3)
        model = model.unload()  # back to the frozen base model for the next run
    json.dump({**meta, "config": to_dict(cfg)}, open(out / "done.json", "w"), indent=2)
    log(f"[{source}/seed{seed}] done: best it={best['it']} val_{sel}={best['score']:.3f} "
        f"time={meta['train_time_s']:.0f}s peak={meta['peak_mem_gb']}GB")
    meta["_model"] = model
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. train.lr=0.01")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    train_one(cfg, args.source, args.seed)


if __name__ == "__main__":
    main()
