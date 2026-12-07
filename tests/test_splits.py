"""Group-aware splits: no leakage between train/calib/test, LOFO folds are clean."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from detect.data.schema import family_of, validate
from detect.data.splits import assign_group_splits, in_distribution_fold, lofo_folds

FAMILIES = {"GPT": ["chatgpt", "gpt4"], "Llama": ["llama-chat"], "Mistral": ["mistral-chat"]}
MODELS = ["chatgpt", "gpt4", "llama-chat", "mistral-chat"]


def synthetic(n_groups=600, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    domains = ["news", "wiki", "abstracts", "reddit"]
    for g in range(n_groups):
        dom = domains[g % 4]
        rows.append(dict(uid=f"h{g}", text=f"human {g}", label=0, model="human", family="human",
                         domain=dom, source="synthetic", group_id=f"g{g}", split=""))
        for m in rng.choice(MODELS, size=rng.integers(1, 4), replace=False):
            rows.append(dict(uid=f"{m}{g}", text=f"{m} {g}", label=1, model=m,
                             family=family_of(m, FAMILIES), domain=dom, source="synthetic",
                             group_id=f"g{g}", split=""))
    return validate(pd.DataFrame(rows))


@pytest.fixture
def df():
    return validate(assign_group_splits(synthetic(), seed=1), require_split=True)


def test_each_group_in_exactly_one_split(df):
    assert (df.groupby("group_id")["split"].nunique() == 1).all()


def test_fractions_stratified_by_domain(df):
    human = df[df.label == 0]
    for _, g in human.groupby("domain"):
        frac = g["split"].value_counts(normalize=True)
        assert frac["train"] == pytest.approx(0.6, abs=0.02)
        assert frac["calib"] == pytest.approx(0.2, abs=0.02)
        assert frac["test"] == pytest.approx(0.2, abs=0.02)


def test_split_is_deterministic():
    a = assign_group_splits(synthetic(), seed=1)
    b = assign_group_splits(synthetic().sample(frac=1, random_state=3), seed=1)
    assert a.set_index("uid")["split"].equals(b.set_index("uid")["split"].loc[a["uid"]])


def _groups(df, mask):
    return set(df.loc[mask, "group_id"])


def test_in_distribution_fold_has_no_group_leakage(df):
    f = in_distribution_fold(df)
    assert not _groups(df, f.train) & _groups(df, f.test)
    assert not _groups(df, f.train) & _groups(df, f.calib)
    assert (df.loc[f.calib, "label"] == 0).all()


def test_lofo_folds_hold_out_family_and_groups(df):
    folds = lofo_folds(df, ["GPT", "Llama", "Mistral"])
    assert len(folds) == 3
    for f in folds:
        train, test = df[f.train], df[f.test]
        assert f.held_out not in set(train["family"])                     # family unseen
        assert set(test.loc[test.label == 1, "family"]) == {f.held_out}   # only F in test
        assert not _groups(df, f.train) & _groups(df, f.test)             # no shared prompts
        assert not _groups(df, f.train) & _groups(df, f.calib)
        assert (df.loc[f.calib, "label"] == 0).all()                      # threshold: humans only
        assert (test.loc[test.label == 0, "split"] == "test").all()


def test_schema_rejects_bad_rows():
    bad = synthetic(4)
    bad.loc[bad.index[0], "label"] = 1   # a "human" model with label 1
    with pytest.raises(ValueError):
        validate(bad)
    with pytest.raises(KeyError):
        family_of("unknown-model", FAMILIES)
