"""The common data schema shared by every data source.

Each loader (RAID, self-generated texts, M4, HC3, ...) returns a DataFrame with
at least REQUIRED_COLUMNS. Extra columns are allowed and are carried along, so a
new source plugs in without changing any downstream code.
"""

from __future__ import annotations

import pandas as pd

HUMAN = "human"

REQUIRED_COLUMNS: dict[str, str] = {
    "uid": "string",       # unique row id (RAID `id`, or a generated uuid)
    "text": "string",
    "label": "int8",       # 0 = human, 1 = AI
    "model": "string",     # generator name or "human"
    "family": "string",    # model family or "human"
    "domain": "string",
    "source": "string",    # dataset name, e.g. "raid"
    "group_id": "string",  # shared by a human text and the AI texts from the same prompt/title
    "split": "string",     # "train" / "calib" / "test" / "" (unassigned)
}

# Optional, documented columns. Loaders fill what they know.
OPTIONAL_COLUMNS: dict[str, str] = {
    "language": "string",
    "title": "string",
    "attack": "string",
    "decoding": "string",
    "repetition_penalty": "string",
    "generation_params": "string",   # JSON string (temperature, top_p, ...)
    "n_scorer_tokens": "int32",      # token count under the primary scorer tokenizer
}


def family_of(model: str, families: dict[str, list[str]]) -> str:
    """Map a generator name to its family using the config's `families` table."""
    if model == HUMAN:
        return HUMAN
    for fam, members in families.items():
        if model in members:
            return fam
    raise KeyError(f"Model {model!r} is not in any family of the config: {sorted(families)}")


def validate(df: pd.DataFrame, require_split: bool = False) -> pd.DataFrame:
    """Check columns and invariants; return df with canonical dtypes. Raises ValueError."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy()
    for col, dtype in {**REQUIRED_COLUMNS, **OPTIONAL_COLUMNS}.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype)

    problems = []
    if df["uid"].duplicated().any():
        problems.append(f"{int(df['uid'].duplicated().sum())} duplicate uids")
    if not df["label"].isin([0, 1]).all():
        problems.append("label must be 0 or 1")
    is_human_model = df["model"] == HUMAN
    if ((df["label"] == 0) != is_human_model).any():
        problems.append("label==0 must coincide with model=='human'")
    if ((df["family"] == HUMAN) != is_human_model).any():
        problems.append("family=='human' must coincide with model=='human'")
    for col in ("text", "group_id", "domain", "source"):
        if df[col].isna().any() or (df[col].str.len() == 0).any():
            problems.append(f"empty values in {col}")
    if require_split:
        bad = ~df["split"].isin(["train", "calib", "test"])
        if bad.any():
            problems.append(f"{int(bad.sum())} rows without a valid split")
    if problems:
        raise ValueError("Schema violations: " + "; ".join(problems))
    return df
