"""Shared fixtures: a tiny random Qwen3 observer/performer pair built offline."""

from __future__ import annotations

import random

import pandas as pd
import pytest
import torch

WORDS = ("the a model text human machine writes reads surprise word token news wiki "
         "paper story river city music data quickly slowly never always because however "
         "light dark green blue small large first last open close").split()


def make_texts(n: int = 20, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(5, 40))) for _ in range(n)]


def _build_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2}
    for w in WORDS:
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                   eos_token="[EOS]")


def _build_model(vocab_size: int, seed: int):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab_size, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=512, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg)


@pytest.fixture(scope="session")
def tiny_scorer(tmp_path_factory):
    """Paths of a tiny observer/performer pair saved to disk + a scorer config."""
    root = tmp_path_factory.mktemp("tiny_scorer")
    tok = _build_tokenizer()
    paths = {}
    for role, seed in (("observer", 1), ("performer", 2)):
        d = root / role
        _build_model(len(tok), seed).save_pretrained(d)
        tok.save_pretrained(d)
        paths[role] = str(d)
    return {"name": "tiny", "observer": paths["observer"], "performer": paths["performer"],
            "dtype": "float32", "attn_implementation": "sdpa"}


@pytest.fixture
def tiny_df():
    texts = make_texts(20)
    return pd.DataFrame({"uid": [f"u{i:03d}" for i in range(len(texts))], "text": texts})
