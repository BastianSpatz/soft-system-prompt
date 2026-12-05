"""A tiny random Qwen3 model + word-level tokenizer with a Qwen-style chat template.

Lets every code path (init, training, snapping, attention, LoRA, eval, sweep CLI) run on CPU in
seconds without downloads. Outputs are meaningless; the tests check mechanics, not quality.
"""
import pytest
import torch

QWEN_LIKE = (
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}<think> </think>{% endif %}{% endif %}"
)
NO_SYSTEM = (
    "{%- for m in messages %}{%- if m.role == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
    "<start_of_turn>{{ m.role }}\n{{ m.content }}<end_of_turn>\n{% endfor %}"
    "{%- if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)

WORDS = ("system user assistant model context question sentence the of is and it old what color "
         "film was answer with one word reply positive or negative great lovely good fine bad awful poor dull "
         "red blue green yellow black white orange purple car house boat bike hat door lamp cup "
         "anna boris chen dara emil fatima goran hana ivan jana you are a helpful assistant . x y u think").split()
SPECIALS = ["[UNK]", "[PAD]", "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<start_of_turn>", "<end_of_turn>", "<<<SOFT_PROMPT_SLOT>>>", "<<<ASSISTANT_TEXT>>>"]


def make_tokenizer(template=QWEN_LIKE):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(SPECIALS + [w for w in dict.fromkeys(WORDS) if w not in SPECIALS])}
    t = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]",
                                  eos_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>",
                                                         "<start_of_turn>", "<end_of_turn>"]})
    # the slot markers must survive as single, non-special words
    tok.chat_template = template
    return tok


def make_model(vocab_size, seed=0):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                      tie_word_embeddings=False)
    cfg._attn_implementation = "eager"
    m = Qwen3ForCausalLM(cfg).float()
    m.generation_config.eos_token_id = None
    from ssp.engine import freeze
    return freeze(m)


@pytest.fixture
def tiny():
    tok = make_tokenizer()
    return make_model(len(tok)), tok


@pytest.fixture
def tiny_dir(tmp_path):
    tok = make_tokenizer()
    m = make_model(len(tok))
    d = tmp_path / "tiny-model"
    m.save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


def tiny_cfg(tmp_path, **train):
    from ssp.config import Config
    cfg = Config(name="t", out_dir=str(tmp_path / "runs"), sources=["toy_qa"], seeds=[0])
    cfg.model.dtype = "float32"
    cfg.model.device = "cpu"
    cfg.model.attn_impl = "eager"
    cfg.data.n_val, cfg.data.n_test, cfg.data.n_train = 8, 8, 200
    cfg.train.iterations, cfg.train.accum, cfg.train.micro_batch, cfg.train.val_every = 6, 2, 4, 3
    cfg.train.max_seq_len = 128
    cfg.eval.targets, cfg.eval.batch_size, cfg.eval.max_new_tokens = ["toy_qa", "toy_cls"], 8, 4
    for k, v in train.items():
        setattr(cfg.train, k, v)
    return cfg
