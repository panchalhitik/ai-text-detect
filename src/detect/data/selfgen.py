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
_ACK = r"(?:sure|certainly|of course|absolutely|okay|ok)"
_HERE = r"(?:here is|here['’]s|here are|below is)"
_TASK = r"(?:article|abstract|post|story|text|version|draft|piece|response|summary|entry)"
# A preamble is a first line that
#   (a) starts like a chat reply, names the task and ends with a colon
#       ("Here's an abstract for the paper "X":"),
#   (b) is an acknowledgement directly followed by "here"/"below", ending with a colon
#       ("Sure, here it is:"), or with . / ! if it names the task ("Sure! Here is the article."),
#   (c) or is a bare acknowledgement ("Certainly!").
# Genuine openers such as "Okay, so this is weird. ...", "Here's the thing." or
# "Okay, ... Here are some questions I have:" are kept.
_ACK_HERE = rf"{_ACK}[,!.]?\s+(?:here|below)\b"
_PREAMBLE = re.compile(
    rf"^\s*(?:(?=[^\n]{{0,250}}\n)(?:{_ACK}|{_HERE})\b[^\n]*\b{_TASK}\b[^\n]*:"
    rf"|(?=[^\n]{{0,150}}\n){_ACK_HERE}[^\n]*:"
    rf"|(?=[^\n]{{0,150}}\n){_ACK_HERE}[^\n]*\b{_TASK}\b[^\n]*[.!]"
    rf"|{_ACK}[!.]?)[ \t]*\n", re.I)
_HRULE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", re.M)
# Chat outros after the text ("Would you like me to expand on ...?")
_OUTRO = re.compile(
    r"would you like me to|(?:let me know|tell me) if you(?:['’]d| would) like"
    r"|if you(?:['’]d| would) like me to|i hope this (?:helps|meets)|feel free to ask"
    r"|\b(?:tweak|adjust|expand on|elaborate on|refine) (?:this|it|any|the)\b", re.I)
_NOTE = re.compile(r"^\s*\(?note:", re.I)
# [text](url), also with a space in the url or cut off at max_new_tokens before the ")"
_MD_LINK = re.compile(r"\[([^\]\n]+)\]\((?:https?://|www\.)[^)\n]*(?:\)|$)", re.M)
_TITLE_LINE = re.compile(r"^\s*(\*\*)?\s*(title|headline|subject)\s*:[^\n]*\n", re.I)
_LABEL_LINE = re.compile(
    r"^\s*(\*\*)?\s*(?:(?:reddit|news|wikipedia(?:-style)?)\s+)?(abstract|article|post|body|text)"
    r"\s*:?\s*(\*\*)?\s*\n", re.I)
# A refusal opens the text with "I cannot / can't / am unable to / I'm sorry, but" followed,
# within the first sentence, by a verb about doing the task.
_REFUSAL = re.compile(
    r"^\s*(?:I['’]m sorry|I am sorry|sorry)?[,.]?\s*(?:but\s+)?"
    r"I\s+(?:cannot|can['’]t|can not|won['’]t|am unable to|['’]m unable to|am not able to)"
    r"\s+(?:help|assist|write|create|provide|generate|fulfil+|comply|produce)\b", re.I)


def is_refusal(text: str) -> bool:
    """True if a (cleaned) generation is the model declining the request."""
    return bool(_REFUSAL.match(text))
_MD_HEADER = re.compile(r"^\s*#{1,6}\s+[^\n]*\n", re.M)
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_ITALIC = re.compile(r"(?<![\w*])\*(?![\s*])([^*\n]+?)(?<!\s)\*(?![\w*])")


def clean_generation(text: str, title: str | None = None) -> str:
    """Strip chat preambles, 'Title:' lines, a repeated title, Markdown headers and bold/italic markers.

    These are chat-formatting artifacts that never occur in the human texts; leaving them
    in would let a detector win on formatting instead of on the writing.
    """
    t = _THINK.sub("", text).strip()
    t = _strip_outro(t)
    t = _HRULE.sub("", t).strip() + "\n"
    for _ in range(4):           # preamble, title line, label line, repeated title, any order
        before = t
        t = _PREAMBLE.sub("", t.lstrip(), count=1)
        t = _TITLE_LINE.sub("", t, count=1)
        t = _LABEL_LINE.sub("", t, count=1)
        if title:
            first, _, rest = t.lstrip().partition("\n")
            if _norm_title(first) == _norm_title(title):
                t = rest
        if t == before:
            break
    t = _MD_HEADER.sub("", t)
    t = _BOLD.sub(r"\1", t)
    t = t.replace("**", "")          # unpaired bold marker, e.g. cut off at max_new_tokens
    t = _ITALIC.sub(r"\1", t)
    t = _MD_LINK.sub(r"\1", t)
    return normalize_whitespace(t)


_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def _norm_title(s: str) -> str:
    s = s.translate(_QUOTES).strip(" \t*#\"'.:")
    return re.sub(r"\s+", " ", s).lower()


def _strip_outro(t: str) -> str:
    """Drop a chat outro: the part after the last horizontal rule, or a last short paragraph."""
    rules = list(_HRULE.finditer(t))
    if rules:
        tail = t[rules[-1].end():].strip()
        if len(tail) <= 400 and (_OUTRO.search(tail) or _NOTE.match(tail)):
            return t[:rules[-1].start()].rstrip()
    head, sep, last = t.rpartition("\n")
    if sep and len(last) <= 300 and _OUTRO.search(last):
        return head.rstrip()
    return t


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
    refused = df["text"].map(is_refusal).astype(bool)
    rep["dropped_refusals"] = df[refused].groupby("model").size().to_dict()
    df = df[~refused]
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
