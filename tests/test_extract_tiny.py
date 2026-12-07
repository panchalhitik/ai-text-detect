"""End-to-end feature extraction on a tiny random model (~20 texts), incl. resume."""

from __future__ import annotations

import json

import numpy as np
import pytest

from detect.features import (CORE_FEATURES, TOKEN_ARRAYS, ZERO_SHOT_SCORES, extract_features,
                             features_from_tokens, load_scorer, load_token_arrays)


def _run(tiny_df, tiny_scorer, out, models, **kw):
    return extract_features(tiny_df, tiny_scorer, out, max_tokens=24, batch_size=4,
                            shard_size=8, device="cpu", models=models, **kw)


@pytest.fixture(scope="module")
def models(tiny_scorer):
    return load_scorer(tiny_scorer, device="cpu")


def test_extract_writes_all_texts(tiny_df, tiny_scorer, models, tmp_path):
    out = _run(tiny_df, tiny_scorer, tmp_path / "feat", models)
    tok = load_token_arrays(out)
    assert sorted(tok["uid"]) == sorted(tiny_df["uid"])
    assert len(list((out / "shards").glob("*.parquet"))) == 3      # 20 texts / 8 per shard
    assert (tok["n_tokens"] <= 24).all()
    for k in TOKEN_ARRAYS:
        lens = tok[k].map(len)
        assert (lens == tok["n_tokens"] - 1).all(), k
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["observer"] == tiny_scorer["observer"] and "environment" in manifest


@pytest.mark.parametrize("cache_dtype,tol", [("float32", 1e-5), ("float16", 3e-2)])
def test_cache_reproduces_device_features(tiny_df, tiny_scorer, models, tmp_path,
                                          cache_dtype, tol):
    """Features re-aggregated on CPU from the cache match those computed at extraction time."""
    out = _run(tiny_df, tiny_scorer, tmp_path / "feat", models, cache_dtype=cache_dtype)
    tok = load_token_arrays(out).sort_values("uid").reset_index(drop=True)
    feats = features_from_tokens(tok).sort_values("uid").reset_index(drop=True)
    for k in (*CORE_FEATURES, *ZERO_SHOT_SCORES):
        np.testing.assert_allclose(feats[k], tok[f"f32_{k}"], rtol=tol, atol=tol, err_msg=k)


def test_batched_equals_single(tiny_df, tiny_scorer, models, tmp_path):
    """Padding inside a batch must not change any text's features."""
    a = load_token_arrays(_run(tiny_df, tiny_scorer, tmp_path / "b4", models))
    b = load_token_arrays(extract_features(tiny_df, tiny_scorer, tmp_path / "b1", max_tokens=24,
                                           batch_size=1, shard_size=8, device="cpu",
                                           models=models))
    a, b = a.set_index("uid"), b.set_index("uid").loc[a.set_index("uid").index]
    np.testing.assert_allclose(a["f32_fast_detectgpt"], b["f32_fast_detectgpt"], rtol=1e-4)
    np.testing.assert_allclose(a["f32_binoculars"], b["f32_binoculars"], rtol=1e-4)


def test_resume_only_recomputes_missing_shard(tiny_df, tiny_scorer, models, tmp_path):
    out = _run(tiny_df, tiny_scorer, tmp_path / "feat", models)
    shards = sorted((out / "shards").glob("*.parquet"))
    before = {p.name: p.stat().st_mtime_ns for p in shards}
    full = load_token_arrays(out).set_index("uid")
    shards[1].unlink()
    _run(tiny_df, tiny_scorer, out, models)
    after = {p.name: p.stat().st_mtime_ns for p in sorted((out / "shards").glob("*.parquet"))}
    assert after[shards[0].name] == before[shards[0].name]
    assert after[shards[2].name] == before[shards[2].name]
    again = load_token_arrays(out).set_index("uid").loc[full.index]
    np.testing.assert_allclose(again["f32_fast_detectgpt"], full["f32_fast_detectgpt"], rtol=1e-5)


def test_refuses_to_mix_runs(tiny_df, tiny_scorer, models, tmp_path):
    out = _run(tiny_df, tiny_scorer, tmp_path / "feat", models)
    other = tiny_df.copy()
    other.loc[0, "text"] = "a different text"
    with pytest.raises(RuntimeError, match="different run"):
        _run(other, tiny_scorer, out, models)


def test_tokenizer_mismatch_is_rejected(tiny_scorer, tmp_path):
    from transformers import AutoTokenizer
    from detect.features import assert_same_tokenizer
    tok = AutoTokenizer.from_pretrained(tiny_scorer["observer"])
    tok2 = AutoTokenizer.from_pretrained(tiny_scorer["observer"])
    assert_same_tokenizer(tok, tok2)
    tok2.add_tokens(["brandnewtoken"])
    with pytest.raises(ValueError):
        assert_same_tokenizer(tok, tok2)
