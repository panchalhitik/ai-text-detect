"""RAID filtering on a tiny CSV with RAID's columns and conventions (no download)."""

from __future__ import annotations

import pandas as pd

from detect.data import raid

ROWS = [
    # id, source_id, model, decoding, repetition_penalty, attack, domain, title, generation
    ("h1", "h1", "human", "", "", "none", "news", "T1", "human news text"),
    ("h2", "h2", "human", "", "", "none", "poetry", "T2", "human poem"),
    ("a1", "h1", "chatgpt", "sampling", "no", "none", "news", "T1", "chatgpt text"),
    ("a2", "h1", "chatgpt", "greedy", "no", "none", "news", "T1", "greedy text"),
    ("a3", "h1", "mpt-chat", "sampling", "yes", "none", "news", "T1", "penalty text"),
    ("a4", "h1", "gpt2", "sampling", "no", "none", "news", "T1", "base model text"),
    ("a5", "h1", "mpt-chat", "sampling", "no", "paraphrase", "news", "T1", "attacked text"),
    ("a6", "h1", "mpt-chat", "sampling", "no", "none", "news", "T1", "mpt text"),
]


def test_read_filtered_keeps_humans_with_null_decoding(tmp_path):
    cols = ["id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain",
            "title", "generation"]
    p = tmp_path / "mini.csv"
    pd.DataFrame(ROWS, columns=cols).assign(adv_source_id="x", prompt="p").to_csv(p, index=False)
    df = raid.read_filtered(p, domains=["news"], models=["chatgpt", "mpt-chat"],
                            decoding="sampling", repetition_penalty="no", attack="none")
    assert sorted(df["id"]) == ["a1", "a6", "h1"]
    assert df.loc[df.id == "h1", "decoding"].isna().all()       # humans: decoding is NaN
    assert (df["repetition_penalty"].dropna() == "no").all()    # "no" stays a string
    inv = raid.inventory(p)
    assert inv["n"].sum() == len(ROWS)
