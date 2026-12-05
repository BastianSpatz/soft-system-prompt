import torch

from conftest import NO_SYSTEM, make_model, make_tokenizer
from ssp.data import Example
from ssp.engine import PromptBuilder, allowed_token_mask, answer_loss, build_inputs, encode, generate, snap
from ssp.softprompt import INITS, init_soft_prompt

EX = Example("1", "toy_qa", "span", {"context": "the car of anna is red", "question": "what color is the car of anna"}, ["red"])


def test_builder_system_slot(tiny):
    _, tok = tiny
    b = PromptBuilder(tok, "system")
    before, after = b.ids("question x", slot=True)
    assert tok.convert_ids_to_tokens(before) == ["<|im_start|>", "system"]
    assert tok.convert_ids_to_tokens(after)[:2] == ["<|im_end|>", "<|im_start|>"]
    assert b.turn_end_id == tok.convert_tokens_to_ids("<|im_end|>")


def test_builder_falls_back_without_system_role():
    tok = make_tokenizer(NO_SYSTEM)
    b = PromptBuilder(tok, "system")
    assert not b.system_ok and b.placement == "user"
    before, after = b.ids("question x", slot=True)
    assert tok.convert_ids_to_tokens(before) == ["<start_of_turn>", "user"]
    assert b.turn_end_id == tok.convert_tokens_to_ids("<end_of_turn>")


def test_left_padding_and_labels(tiny):
    model, tok = tiny
    b = PromptBuilder(tok, "system")
    P = torch.randn(4, 32)
    items = [encode(b, EX, True, True), encode(b, Example("2", "toy_cls", "label", {"sentence": "the film was good"}, ["positive"]), True, True)]
    x, mask, pos, lab = build_inputs(model, items, P)
    n0 = items[0].length(4)
    assert mask[0].sum() == n0 and mask[0, -1] == 1
    assert (lab[0] != -100).sum() == len(items[0].answer)        # only answer tokens are supervised
    assert torch.equal(x[0, -n0 + 2:-n0 + 6], P)                  # soft prompt right after "<|im_start|> system"
    assert pos[0, -1] == n0 - 1


def test_loss_backprops_only_into_prompt(tiny):
    model, tok = tiny
    b = PromptBuilder(tok, "system")
    P = torch.nn.Parameter(torch.randn(4, 32))
    loss = answer_loss(model, [encode(b, EX, True, True)], P)
    loss.backward()
    assert P.grad is not None and P.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())


def _batch(tok):
    b = PromptBuilder(tok, "system")
    exs = [Example(str(i), "toy_qa", "span", {"context": f"the {o} of anna is {c}", "question": f"what color is the {o} of anna"}, [c])
           for i, (o, c) in enumerate([("car", "red"), ("boat", "blue"), ("hat", "green"), ("cup", "black")])]
    return [encode(b, e, True, True) for e in exs]


def test_gradient_matches_finite_difference(tiny):
    """d loss / d P from autograd equals a central finite difference along a random direction."""
    model, tok = tiny
    batch = _batch(tok)
    torch.manual_seed(1)
    P = torch.nn.Parameter(torch.randn(16, 32) * 0.5)
    answer_loss(model, batch, P).backward()
    d = torch.randn_like(P)
    d /= d.norm()
    eps = 1e-2
    with torch.no_grad():
        fd = (answer_loss(model, batch, P + eps * d) - answer_loss(model, batch, P - eps * d)).item() / (2 * eps)
    assert abs(fd - (P.grad * d).sum().item()) < 0.05 * abs(fd) + 1e-4


def test_optimizing_prompt_lowers_loss(tiny):
    """A random 2-layer model has little to elicit (Petrov et al. 2024), so we only require a clear drop."""
    model, tok = tiny
    batch = _batch(tok)
    P = torch.nn.Parameter(torch.randn(16, 32) * 0.5)
    opt = torch.optim.Adam([P], lr=0.05)
    with torch.no_grad():
        start = answer_loss(model, batch, P).item()
    for _ in range(100):
        opt.zero_grad()
        answer_loss(model, batch, P).backward()
        opt.step()
    with torch.no_grad():
        assert answer_loss(model, batch, P).item() < start - 0.1


def test_generate_runs_with_and_without_prompt(tiny):
    model, tok = tiny
    b = PromptBuilder(tok, "system")
    assert len(generate(model, b, [EX, EX], None, max_new_tokens=3)) == 2
    assert len(generate(model, b, [EX], torch.randn(4, 32), max_new_tokens=3)) == 1
    assert len(generate(model, b, [EX], None, max_new_tokens=3, system="reply positive or negative")) == 1


def test_snap_returns_allowed_tokens(tiny):
    model, tok = tiny
    W = model.get_input_embeddings().weight
    allowed = allowed_token_mask(tok, W.shape[0])
    ids, Ps, cos = snap(W[[20, 30]].detach() + 1e-4, W, allowed)
    assert ids.tolist() == [20, 30] and torch.allclose(cos, torch.ones(2), atol=1e-3)
    assert not allowed[tok.convert_tokens_to_ids("<|im_start|>")]


def test_all_inits(tiny):
    model, tok = tiny
    train = [EX] * 20
    for kind in INITS:
        P = init_soft_prompt(kind, 5, model, tok, train, "toy_qa", seed=0)
        assert P.shape == (5, 32) and torch.isfinite(P).all(), kind
