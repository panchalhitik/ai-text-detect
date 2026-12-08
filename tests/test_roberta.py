"""RoBERTa baseline: data selection, a tiny end-to-end fine-tune on CPU, resume, evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from detect.data.splits import assign_group_splits, in_distribution_fold, lofo_folds
from detect.evaluate import _EXTERNAL_CACHE, _detector_external
from detect.roberta import (fold_plan, load_scores, run_roberta, split_validation,
                            subsample_stratified)

from conftest import _build_tokenizer
from test_splits import synthetic

RCFG = {"max_length": 32, "epochs": 3, "lr": 3e-3, "batch_size": 16, "eval_batch_size": 64,
        "weight_decay": 0.01, "warmup_ratio": 0.0, "max_grad_norm": 1.0, "fp16": True,
        "max_train_texts": None, "val_fraction": 0.2, "class_weight": "balanced"}


def _data(n_groups=120):
    df = assign_group_splits(synthetic(n_groups), seed=0)
    rng = np.random.default_rng(0)
    human_words = "the river city music news wiki paper story".split()
    ai_words = "model machine token data surprise quickly always however".split()
    df["text"] = [" ".join(rng.choice(ai_words if y else human_words, size=12))
                  for y in df["label"]]
    return df.reset_index(drop=True)


@pytest.fixture(scope="module")
def tiny_roberta(tmp_path_factory):
    from transformers import RobertaConfig, RobertaForSequenceClassification
    d = tmp_path_factory.mktemp("tiny_roberta")
    tok = _build_tokenizer()
    torch.manual_seed(0)
    cfg = RobertaConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2,
                        num_attention_heads=4, intermediate_size=64,
                        max_position_embeddings=80, pad_token_id=tok.pad_token_id,
                        type_vocab_size=1, num_labels=2)
    RobertaForSequenceClassification(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


def test_validation_split_is_group_disjoint():
    df = _data()
    fold = in_distribution_fold(df)
    tr, val = split_validation(df, fold.train, 0.2, seed=0)
    assert not (tr & val).any() and ((tr | val) == fold.train).all()
    assert not set(df.loc[tr, "group_id"]) & set(df.loc[val, "group_id"])
    n_groups = df.loc[fold.train, "group_id"].nunique()
    assert df.loc[val, "group_id"].nunique() == round(0.2 * n_groups)


def test_subsample_keeps_generator_shares():
    df = _data(400)
    mask = (df["split"] == "train").to_numpy()
    sub = subsample_stratified(df, mask, 300, seed=0)
    assert sub.sum() == 300 and not (sub & ~mask).any()
    share_all = df.loc[mask, "model"].value_counts(normalize=True)
    share_sub = df.loc[sub, "model"].value_counts(normalize=True)
    assert (share_sub.reindex(share_all.index).fillna(0) - share_all).abs().max() < 0.02
    assert (subsample_stratified(df, mask, None, 0) == mask).all()
    assert (subsample_stratified(df, mask, 300, 0) == sub).all()      # deterministic


def test_plan_never_uses_held_out_family_for_training():
    df = _data()
    fam = sorted(set(df.loc[df.label == 1, "family"]))[0]
    fold = lofo_folds(df, [fam])[0]
    p = fold_plan(df, fold, RCFG, seed=0)
    assert not (df.loc[p["train"] | p["val"], "family"] == fam).any()
    assert not (p["train"] & (fold.calib | fold.test)).any()
    assert (p["score"] == (fold.calib | fold.test)).all()


def test_tiny_roberta_end_to_end_resume_and_evaluate(tiny_roberta, tmp_path):
    df = _data()
    fold = in_distribution_fold(df)
    rcfg = dict(RCFG, model=tiny_roberta)
    logs = []
    files = run_roberta(df, [fold], rcfg, tmp_path, seeds=[0], device="cpu", log=logs.append)
    assert len(files) == 1
    s = load_scores(tmp_path)
    assert set(s["uid"]) == set(df.loc[fold.calib | fold.test, "uid"])
    assert np.isfinite(s["score"]).all()
    # the toy task is easy: AI texts must score higher than human texts
    y = df.set_index("uid").loc[s["uid"], "label"].to_numpy()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, s["score"]) > 0.95

    # resume: nothing is retrained
    assert run_roberta(df, [fold], rcfg, tmp_path, seeds=[0], device="cpu",
                       log=logs.append) == []
    assert any("skipped" in m for m in logs)
    # a different setting must not be mixed into the same folder
    with pytest.raises(RuntimeError, match="different run"):
        run_roberta(df, [fold], dict(rcfg, lr=1e-4), tmp_path, seeds=[0], device="cpu")

    # evaluation reads the scores for the right fold and refuses missing ones
    _EXTERNAL_CACHE.clear()
    scores, _ = _detector_external(df, fold, {"path": str(tmp_path), "seed": 0}, seed=0)
    need = fold.calib | fold.test
    assert np.isfinite(scores[need]).all() and np.isnan(scores[~need]).all()
    other = lofo_folds(df, [sorted(set(df.loc[df.label == 1, "family"]))[0]])[0]
    with pytest.raises(ValueError, match="no score"):
        _detector_external(df, other, {"path": str(tmp_path), "seed": 0}, seed=0)
    _EXTERNAL_CACHE.clear()


def test_same_seed_gives_same_scores(tiny_roberta, tmp_path):
    df = _data(60)
    fold = in_distribution_fold(df)
    rcfg = dict(RCFG, model=tiny_roberta, epochs=1)
    run_roberta(df, [fold], rcfg, tmp_path / "a", seeds=[0], device="cpu", log=lambda m: None)
    run_roberta(df, [fold], rcfg, tmp_path / "b", seeds=[0], device="cpu", log=lambda m: None)
    a, b = load_scores(tmp_path / "a"), load_scores(tmp_path / "b")
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.slow
def test_real_roberta_base_runs_on_cpu(tmp_path):
    """Downloads roberta-base (~500 MB) once; 1 short epoch on a few texts."""
    df = _data(24)
    fold = in_distribution_fold(df)
    rcfg = dict(RCFG, model="roberta-base", epochs=1, lr=2e-5, max_length=64)
    run_roberta(df, [fold], rcfg, tmp_path, seeds=[0], device="cpu", log=print)
    s = load_scores(tmp_path)
    assert len(s) == int((fold.calib | fold.test).sum()) and np.isfinite(s["score"]).all()
