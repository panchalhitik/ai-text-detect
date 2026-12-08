"""RAID (liamdugan/raid, MIT) -> common schema.

We use the official non-adversarial train file `train_none.csv` (~800 MB, same
columns as `train.csv` but without attacked rows), read in chunks so it never
has to fit in memory at once.

RAID facts this module relies on (checked against the data, see `inventory`):
* Columns: id, adv_source_id, source_id, model, decoding, repetition_penalty,
  attack, domain, title, prompt, generation. The text is in `generation`.
* Human rows have model == "human" and decoding / repetition_penalty = NaN, so the
  decoding filters are applied to AI rows only.
* `source_id` of a generation is the `id` of the human text it was written from;
  for a human row source_id == id. We use source_id as `group_id`.
"""

from __future__ import annotations

import json
import os
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .clean import normalize_whitespace
from .schema import HUMAN, family_of, validate

USECOLS = ["id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain",
           "title", "generation"]


def download(url: str, dest: str | os.PathLike) -> Path:
    """Download once (to dest.part, then rename). Skips if dest exists."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[raid] downloading {url} -> {dest}", flush=True)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    os.replace(tmp, dest)
    return dest


def _chunks(csv_path: str | os.PathLike, chunksize: int = 100_000):
    # keep_default_na=False + na_values=[""] keeps strings like "none" / "no" as strings
    yield from pd.read_csv(csv_path, usecols=USECOLS, chunksize=chunksize, dtype=str,
                           keep_default_na=False, na_values=[""])


def inventory(csv_path: str | os.PathLike) -> pd.DataFrame:
    """Row counts per (model, domain, decoding, repetition_penalty, attack)."""
    counts: Counter = Counter()
    keys = ["model", "domain", "decoding", "repetition_penalty", "attack"]
    for ch in _chunks(csv_path):
        ch = ch[keys].fillna("<NA>")
        counts.update(map(tuple, ch.to_numpy()))
    inv = pd.DataFrame([(*k, v) for k, v in counts.items()], columns=[*keys, "n"])
    return inv.sort_values(keys).reset_index(drop=True)


def read_filtered(csv_path: str | os.PathLike, domains: list[str], models: list[str],
                  decoding: str, repetition_penalty: str, attack: str = "none") -> pd.DataFrame:
    """Human rows of the given domains + AI rows matching the decoding filters."""
    parts = []
    for ch in _chunks(csv_path):
        ch = ch[ch["domain"].isin(domains) & (ch["attack"] == attack)]
        is_h = ch["model"] == HUMAN
        is_ai = (ch["model"].isin(models) & (ch["decoding"] == decoding)
                 & (ch["repetition_penalty"] == repetition_penalty))
        parts.append(ch[is_h | is_ai])
    df = pd.concat(parts, ignore_index=True)
    return df.dropna(subset=["generation", "source_id", "id"])


def count_tokens(texts: list[str], tokenizer_name: str, cap: int, char_window: int = 4000,
                 batch: int = 1000) -> np.ndarray:
    """Scorer-token counts, capped at `cap` (only the first `char_window` chars are tokenized)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name, token=os.environ.get("HF_TOKEN"))
    out = np.empty(len(texts), dtype=np.int32)
    for s in range(0, len(texts), batch):
        enc = tok([t[:char_window] for t in texts[s:s + batch]], add_special_tokens=True,
                  truncation=True, max_length=cap)["input_ids"]
        out[s:s + batch] = [len(e) for e in enc]
    return out


def _sample_per_domain(df: pd.DataFrame, n_total: int, domains: list[str],
                       rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Equal share per domain; if a domain is short, the remainder goes to the others."""
    avail = {d: int((df["domain"] == d).sum()) for d in domains}
    quota = {d: 0 for d in domains}
    remaining, open_domains = n_total, [d for d in domains if avail[d] > 0]
    while remaining > 0 and open_domains:
        share = max(1, remaining // len(open_domains))
        for d in list(open_domains):
            take = min(share, avail[d] - quota[d], remaining)
            quota[d] += take
            remaining -= take
            if quota[d] >= avail[d]:
                open_domains.remove(d)
            if remaining == 0:
                break
    picked = [g.iloc[rng.permutation(len(g))[:quota[d]]] for d, g in df.groupby("domain")
              if d in quota]
    return pd.concat(picked), quota


def build_subset(cfg: dict, csv_path: str | os.PathLike, report_path: str | os.PathLike | None = None
                 ) -> pd.DataFrame:
    """Build the midterm subset in the common schema (with splits assigned)."""
    from .splits import assign_group_splits

    rc, dc = cfg["data"]["raid"], cfg["data"]
    rng = np.random.default_rng(cfg["seed"])
    report: dict = {"filters": {k: rc[k] for k in ("domains", "models", "decoding",
                                                   "repetition_penalty", "attack")}}

    raw = read_filtered(csv_path, rc["domains"], rc["models"], rc["decoding"],
                        rc["repetition_penalty"], rc["attack"])
    report["after_filters"] = raw.groupby(["model", "domain"]).size().unstack(fill_value=0).to_dict()
    missing = [m for m in rc["models"] if m not in set(raw["model"])]
    if missing:
        raise ValueError(f"No RAID rows for {missing} with decoding={rc['decoding']}, "
                         f"repetition_penalty={rc['repetition_penalty']}. Check the inventory.")

    # Same cleaning for both classes
    raw["text"] = raw["generation"].map(normalize_whitespace)
    raw = raw[raw["text"].str.len() > 0]
    n0 = len(raw)
    raw = raw.drop_duplicates("text", keep="first")
    report["dropped_exact_duplicates"] = n0 - len(raw)

    raw["n_scorer_tokens"] = count_tokens(raw["text"].tolist(), dc["tokenizer"], dc["max_tokens"])
    short = raw["n_scorer_tokens"] < dc["min_tokens"]
    report["dropped_short"] = raw[short].groupby("model").size().to_dict()
    raw = raw[~short]

    human = raw[raw["model"] == HUMAN]
    ai = raw[raw["model"] != HUMAN]
    # Keep only AI texts whose human source survived, so every AI text has a human counterpart
    ai = ai[ai["source_id"].isin(set(human["id"]))]

    human_s, h_quota = _sample_per_domain(human, rc["n_human"], rc["domains"], rng)
    report["human_quota"] = h_quota
    ai_parts, ai_quota = [], {}
    for m in rc["models"]:
        part, q = _sample_per_domain(ai[ai["model"] == m], rc["n_per_model"], rc["domains"], rng)
        ai_parts.append(part)
        ai_quota[m] = q
    report["ai_quota"] = ai_quota
    sub = pd.concat([human_s, *ai_parts], ignore_index=True)

    families = cfg["families"]
    out = pd.DataFrame({
        "uid": sub["id"],
        "text": sub["text"],
        "label": (sub["model"] != HUMAN).astype("int8"),
        "model": sub["model"],
        "family": sub["model"].map(lambda m: family_of(m, families)),
        "domain": sub["domain"],
        "source": "raid",
        "group_id": sub["source_id"],
        "split": "",
        "language": "en",
        "title": sub["title"],
        "attack": sub["attack"],
        "decoding": sub["decoding"],
        "repetition_penalty": sub["repetition_penalty"],
        "n_scorer_tokens": sub["n_scorer_tokens"],
    })
    sc = cfg["data"]["split"]
    out = assign_group_splits(out, sc["fractions"], seed=cfg["seed"], stratify=sc["stratify"])
    out = validate(out, require_split=True)
    out = out.sort_values(["label", "model", "domain", "uid"]).reset_index(drop=True)

    report["final_counts"] = (out.groupby(["model", "split"]).size().unstack(fill_value=0)
                              .to_dict(orient="index"))
    report["final_by_domain"] = (out.groupby(["model", "domain"]).size().unstack(fill_value=0)
                                 .to_dict(orient="index"))
    report["n_total"] = len(out)
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")
    return out
