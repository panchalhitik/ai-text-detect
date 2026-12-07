"""Checks against real Hugging Face models (network). Run with: pytest -m slow"""

from __future__ import annotations

from pathlib import Path

import pytest

from detect.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
@pytest.mark.parametrize("scorer_yaml", ["qwen3_1.7b.yaml", "qwen3_0.6b_dev.yaml"])
def test_scorer_pair_shares_tokenizer(scorer_yaml):
    """Binoculars/Fast-DetectGPT need identical vocabularies (only tokenizer files are downloaded)."""
    from transformers import AutoTokenizer
    from detect.features import assert_same_tokenizer
    sc = load_config(ROOT / "configs" / "scorers" / scorer_yaml)["scorer"]
    a = AutoTokenizer.from_pretrained(sc["observer"])
    b = AutoTokenizer.from_pretrained(sc["performer"])
    assert_same_tokenizer(a, b)
    assert a.bos_token is None or a("hello")["input_ids"][0] == a.bos_token_id


@pytest.mark.slow
def test_real_pair_end_to_end(tmp_path):
    """Qwen3-0.6B pair on 20 texts (downloads ~2.4 GB). Sanity: AI-like text is less surprising."""
    import pandas as pd
    from detect.features import extract_features, load_token_arrays
    sc = load_config(ROOT / "configs" / "scorers" / "qwen3_0.6b_dev.yaml")["scorer"]
    ai_like = ("Regular exercise plays a crucial role in maintaining both physical and mental "
               "well-being. It helps to strengthen the heart, improve circulation, and boost "
               "overall energy levels throughout the day.")
    human_like = ("My knees hate running, but my brain weirdly loves it. Tuesday I did 4k in the "
                  "sleet, swore at a goose, and came home grinning like an idiot.")
    df = pd.DataFrame({"uid": ["ai", "human"], "text": [ai_like, human_like]})
    out = extract_features(df, sc, tmp_path / "f", max_tokens=256, batch_size=2, shard_size=8,
                           device="cpu")
    tok = load_token_arrays(out).set_index("uid")
    assert tok.loc["ai", "f32_mean_logp"] > tok.loc["human", "f32_mean_logp"]
