"""Self-generated texts from modern small open models -> common schema.

Prompts come from the *human* texts already in the base dataset: each generated text is
written from a human text's title, asks for about as many words as that human text has,
and joins that human text's group (same `group_id`, hence the same split). So every new
AI text has a human counterpart with the same topic and length, and the existing
train/calib/test split is reused unchanged.
"""

from __future__ import annotations

import json
import re
import uuid

import numpy as np
import pandas as pd

from .clean import normalize_whitespace
from .schema import HUMAN, family_of, validate

_NS = uuid.UUID("6f1d3c52-2a51-4d8e-9a43-1f0e3b7c9d10")   # fixed namespace for stable uids


def build_prompts(base: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One prompt row per sampled human text (same prompts for every generator).

    cfg = the `selfgen` config section: n_prompts, templates {domain: str},
    min_words, max_words, seed.
    """
    human = base[(base["label"] == 0) & base["domain"].isin(cfg["templates"])]
    human = human.dropna(subset=["title"])
    rng = np.random.default_rng(cfg["seed"])
    domains = sorted(cfg["templates"])
    per_dom = cfg["n_prompts"] // len(domains)
    parts = []
    for dom in domains:
        h = human[human["domain"] == dom].sort_values("uid")
        if len(h) < per_dom:
            raise ValueError(f"Only {len(h)} human texts with titles in {dom}, need {per_dom}")
        parts.append(h.iloc[rng.permutation(len(h))[:per_dom]])
    h = pd.concat(parts, ignore_index=True)
    words = h["text"].str.split().str.len().clip(cfg["min_words"], cfg["max_words"])
    words = (np.round(words / 10) * 10).astype(int)
    titles = h["title"].map(lambda t: " ".join(str(t).split()))      # titles can contain newlines
    prompts = [cfg["templates"][d].format(title=t, n=n)
               for d, t, n in zip(h["domain"], titles, words)]
    return pd.DataFrame({
        "prompt_id": h["group_id"].astype(str) + ":" + h["uid"].astype(str),
        "group_id": h["group_id"], "human_uid": h["uid"], "domain": h["domain"],
        "split": h["split"], "title": titles, "n_words": words, "prompt": prompts,
    })


# ---- Cleaning of chat outputs -------------------------------------------------------------
_THINK = re.compile(r"<think>.*?</think>", re.S)
_PREAMBLE = re.compile(
    r"^\s*(sure|certainly|of course|absolutely|okay|ok|here is|here's|here are|below is)\b[^\n]*"
    r"(:|!|\.)\s*\n", re.I)
_TITLE_LINE = re.compile(r"^\s*(\*\*)?\s*(title|headline|subject)\s*:[^\n]*\n", re.I)
_LABEL_LINE = re.compile(r"^\s*(\*\*)?\s*(abstract|article|post|body)\s*:?\s*(\*\*)?\s*\n", re.I)
_MD_HEADER = re.compile(r"^\s*#{1,6}\s+[^\n]*\n", re.M)
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_ITALIC = re.compile(r"(?<![\w*])\*(?![\s*])([^*\n]+?)(?<!\s)\*(?![\w*])")


def clean_generation(text: str, title: str | None = None) -> str:
    """Strip chat preambles, 'Title:' lines, a repeated title, Markdown headers and bold/italic markers.

    These are chat-formatting artifacts that never occur in the human texts; leaving them
    in would let a detector win on formatting instead of on the writing.
    """
    t = _THINK.sub("", text).strip() + "\n"
    for _ in range(3):           # preamble, then title line, then a label line, in any order
        before = t
        t = _PREAMBLE.sub("", t, count=1)
        t = _TITLE_LINE.sub("", t, count=1)
        t = _LABEL_LINE.sub("", t, count=1)
        if title:
            first, _, rest = t.lstrip().partition("\n")
            if first.strip(" *#\"'").lower() == title.strip().lower():
                t = rest
        if t == before:
            break
    t = _MD_HEADER.sub("", t)
    t = _BOLD.sub(r"\1", t)
    t = t.replace("**", "")          # unpaired bold marker, e.g. cut off at max_new_tokens
    t = _ITALIC.sub(r"\1", t)
    return normalize_whitespace(t)


def build_selfgen_dataset(raw: pd.DataFrame, prompts: pd.DataFrame, families: dict,
                          tokenizer_name: str, min_tokens: int, max_tokens: int,
                          report: dict | None = None) -> pd.DataFrame:
    """Raw generations (model, prompt_id, generation, params) -> cleaned rows in the schema."""
    from .raid import count_tokens
    df = raw.merge(prompts, on="prompt_id", how="left", validate="many_to_one")
    if df["group_id"].isna().any():
        raise ValueError("Some generations do not match a prompt")
    df["text"] = [clean_generation(g, t) for g, t in zip(df["generation"], df["title"])]
    rep = report if report is not None else {}
    rep["raw"] = df.groupby("model").size().to_dict()
    df = df[df["text"].str.len() > 0]
    n0 = len(df)
    df = df.drop_duplicates("text")
    rep["dropped_exact_duplicates"] = n0 - len(df)
    df["n_scorer_tokens"] = count_tokens(df["text"].tolist(), tokenizer_name, max_tokens)
    short = df["n_scorer_tokens"] < min_tokens
    rep["dropped_short"] = df[short].groupby("model").size().to_dict()
    df = df[~short]
    out = pd.DataFrame({
        "uid": [str(uuid.uuid5(_NS, f"{m}|{p}")) for m, p in zip(df["model"], df["prompt_id"])],
        "text": df["text"],
        "label": 1,
        "model": df["model"],
        "family": df["model"].map(lambda m: family_of(m, families)),
        "domain": df["domain"],
        "source": "selfgen",
        "group_id": df["group_id"],
        "split": df["split"],
        "language": "en",
        "title": df["title"],
        "attack": "none",
        "decoding": "sampling",
        "generation_params": df["params"],
        "n_scorer_tokens": df["n_scorer_tokens"],
    })
    if (out["model"] == HUMAN).any():
        raise ValueError("Generator named 'human'")
    out = validate(out, require_split=True).sort_values(["model", "uid"]).reset_index(drop=True)
    rep["final"] = out.groupby(["model", "split"]).size().unstack(fill_value=0).to_dict(orient="index")
    return out


def params_json(**kw) -> str:
    return json.dumps(kw, sort_keys=True)
