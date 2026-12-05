"""Model loading, chat-template handling, batching, loss, generation and snapping.

Layout of every sequence (left-padded so answers line up at the right edge):

    [pad ...] [template tokens before slot] [P_0 .. P_{L-1}] [template tokens after slot, user turn,
    generation prompt] [answer tokens + end-of-turn]   <- answer only during training

`placement` decides where the slot sits:
  system  - the soft prompt *is* the system message content (falls back to `user` when the chat
            template has no system role, e.g. Gemma-2)
  user    - at the start of the user message
  prefix  - before the whole sequence (before BOS)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data import Example
from .prompts import user_text

SOFT_MARK = "<<<SOFT_PROMPT_SLOT>>>"
_ASSIST_MARK = "<<<ASSISTANT_TEXT>>>"


# ---------------------------------------------------------------- loading

def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_model(mcfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(mcfg.name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, mcfg.dtype)
    kw = {"attn_implementation": mcfg.attn_impl}
    if mcfg.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    try:
        model = AutoModelForCausalLM.from_pretrained(mcfg.name, dtype=dtype, **kw)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(mcfg.name, torch_dtype=dtype, **kw)
    if not mcfg.load_in_4bit:
        model.to(resolve_device(mcfg.device))
    freeze(model)
    return model, tok


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def model_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


# ---------------------------------------------------------------- chat template

class PromptBuilder:
    """Turns a user message into token ids before / after the soft-prompt slot."""

    def __init__(self, tok, placement: str = "system", thinking: bool = False):
        self.tok = tok
        self.thinking = thinking
        self.system_ok = self._probe_system()
        self.placement = "user" if (placement == "system" and not self.system_ok) else placement
        self.turn_end_id = self._turn_end_id()

    def _render(self, messages, gen_prompt=True) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen_prompt,
                                            enable_thinking=self.thinking)

    def _probe_system(self) -> bool:
        try:
            self._render([{"role": "system", "content": "x"}, {"role": "user", "content": "y"}])
            return True
        except Exception:
            return False

    def _turn_end_id(self) -> int:
        """Token that closes an assistant turn (<|im_end|>, <|eot_id|>, <end_of_turn>, </s>, ...)."""
        try:
            text = self._render([{"role": "user", "content": "u"},
                                 {"role": "assistant", "content": _ASSIST_MARK}], gen_prompt=False)
            tail = text.split(_ASSIST_MARK, 1)[1]
            ids = self.tok(tail, add_special_tokens=False)["input_ids"]
            if ids:
                return ids[0]
        except Exception:
            pass
        return self.tok.eos_token_id

    def _enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"] if s else []

    def ids(self, user: str, slot: bool, system: str | None = None) -> tuple[list[int], list[int]]:
        """Return (before, after). With slot=False everything is in `after`; `system` adds a text
        system prompt (used by the E1 baselines)."""
        if not slot:
            if system and self.system_ok:
                msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            else:
                msgs = [{"role": "user", "content": f"{system}\n\n{user}" if system else user}]
            return [], self._enc(self._render(msgs))
        if self.placement == "prefix":
            return [], self._enc(self._render([{"role": "user", "content": user}]))
        if self.placement == "system":
            msgs = [{"role": "system", "content": SOFT_MARK}, {"role": "user", "content": user}]
        else:
            msgs = [{"role": "user", "content": f"{SOFT_MARK}\n{user}"}]
        before, after = self._render(msgs).split(SOFT_MARK)
        return self._enc(before), self._enc(after)


@dataclass
class Encoded:
    before: list[int]
    after: list[int]
    answer: list[int]  # empty for generation

    def length(self, L: int) -> int:
        return len(self.before) + L + len(self.after) + len(self.answer)


def encode(builder: PromptBuilder, ex: Example, slot: bool, with_answer: bool,
           max_answer_tokens: int = 64, system: str | None = None) -> Encoded:
    before, after = builder.ids(user_text(ex), slot, system)
    ans = []
    if with_answer:
        ans = builder.tok(ex.target, add_special_tokens=False)["input_ids"][:max_answer_tokens] + [builder.turn_end_id]
    return Encoded(before, after, ans)


# ---------------------------------------------------------------- batching

def build_inputs(model, items: list[Encoded], P: torch.Tensor | None):
    """Left-padded inputs_embeds, attention_mask, position_ids and labels (-100 except answers)."""
    emb = model.get_input_embeddings()
    dev, dt = emb.weight.device, emb.weight.dtype
    L = 0 if P is None else P.shape[0]
    seqs, labels = [], []
    for it in items:
        parts = []
        if it.before:
            parts.append(emb(torch.tensor(it.before, device=dev)))
        if P is not None:
            parts.append(P.to(dt))
        parts.append(emb(torch.tensor(it.after + it.answer, device=dev)))
        seqs.append(torch.cat(parts, 0))
        labels.append([-100] * (len(it.before) + L + len(it.after)) + it.answer)
    T = max(s.shape[0] for s in seqs)
    B, d = len(seqs), seqs[0].shape[1]
    x = torch.zeros(B, T, d, device=dev, dtype=dt)
    mask = torch.zeros(B, T, device=dev, dtype=torch.long)
    lab = torch.full((B, T), -100, device=dev, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labels)):
        n = s.shape[0]
        x[i, T - n:] = s
        mask[i, T - n:] = 1
        lab[i, T - n:] = torch.tensor(l, device=dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return x, mask, pos, lab


def answer_loss(model, items: list[Encoded], P: torch.Tensor | None) -> torch.Tensor:
    """Eq. (1): teacher-forced CE on answer tokens (incl. end-of-turn), averaged per example, then over the batch.
    Only the last K positions' logits are computed (answers sit at the right edge)."""
    x, mask, pos, lab = build_inputs(model, items, P)
    K = max(len(it.answer) for it in items) + 1
    try:
        logits = model(inputs_embeds=x, attention_mask=mask, position_ids=pos, logits_to_keep=K).logits
    except TypeError:
        logits = model(inputs_embeds=x, attention_mask=mask, position_ids=pos).logits[:, -K:]
    pred = logits[:, :-1].float()               # positions predicting the last K-1 tokens
    tgt = lab[:, -(K - 1):]
    ce = F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1), ignore_index=-100,
                         reduction="none").view(tgt.shape)
    valid = (tgt != -100).float()
    per_ex = (ce * valid).sum(1) / valid.sum(1).clamp(min=1)
    return per_ex.mean()


@torch.no_grad()
def generate(model, builder: PromptBuilder, examples: list[Example], P: torch.Tensor | None,
             batch_size: int = 16, max_new_tokens: int = 128, system: str | None = None) -> list[str]:
    slot = P is not None
    tok = builder.tok
    eos = {builder.turn_end_id}
    gc_eos = getattr(model.generation_config, "eos_token_id", None)
    if gc_eos is not None:
        eos |= set(gc_eos if isinstance(gc_eos, (list, tuple)) else [gc_eos])
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    outs = []
    for i in range(0, len(examples), batch_size):
        chunk = examples[i:i + batch_size]
        items = [encode(builder, e, slot, False, system=system) for e in chunk]
        x, mask, _, _ = build_inputs(model, items, P)
        gen = model.generate(inputs_embeds=x, attention_mask=mask, max_new_tokens=max_new_tokens,
                             do_sample=False, temperature=None, top_p=None, top_k=None,
                             eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id)
        outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return [o.strip() for o in outs]


# ---------------------------------------------------------------- vocabulary / snapping

def allowed_token_mask(tok, vocab_rows: int) -> torch.Tensor:
    """True for ordinary vocabulary tokens (V_ns in Eq. 2): no special/added-special tokens, no padding rows."""
    n = min(len(tok), vocab_rows)
    mask = torch.zeros(vocab_rows, dtype=torch.bool)
    mask[:n] = True
    special = set(tok.all_special_ids or [])
    for tid, added in getattr(tok, "added_tokens_decoder", {}).items():
        if getattr(added, "special", False):
            special.add(tid)
    for tid in special:
        if 0 <= tid < vocab_rows:
            mask[tid] = False
    return mask


@torch.no_grad()
def snap(P: torch.Tensor, W: torch.Tensor, allowed: torch.Tensor, chunk: int = 32768):
    """Eq. (2): nearest allowed vocabulary token by cosine. Returns (ids, snapped embeddings, cosines)."""
    Pn = F.normalize(P.float(), dim=-1)
    best = torch.full((P.shape[0],), -math.inf, device=P.device)
    best_id = torch.zeros(P.shape[0], dtype=torch.long, device=P.device)
    allowed = allowed.to(P.device)
    for s in range(0, W.shape[0], chunk):
        Wc = F.normalize(W[s:s + chunk].float().to(P.device), dim=-1)
        sims = Pn @ Wc.T
        sims[:, ~allowed[s:s + chunk]] = -math.inf
        v, j = sims.max(-1)
        upd = v > best
        best[upd], best_id[upd] = v[upd], j[upd] + s
    return best_id, W[best_id].to(P.device, P.dtype), best
