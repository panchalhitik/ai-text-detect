"""Group-aware splits and evaluation folds.

Rules (see README):
* Splits are assigned per `group_id`, never per row, so a human text and the AI
  texts written from the same prompt always share a split.
* Groups are split once into train/calib/test (60/20/20 by default), stratified
  by domain, and reused by every fold and every detector.
* The threshold is calibrated on human texts of the `calib` split only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SPLITS = ("train", "calib", "test")


def assign_group_splits(df: pd.DataFrame, fractions: dict[str, float] | None = None,
                        seed: int = 0, stratify: str | None = "domain") -> pd.DataFrame:
    """Return a copy of df with a `split` column assigned per group_id.

    Each group gets the domain of its rows (groups must not span domains when
    stratifying). Within each stratum the groups are shuffled and cut by the
    given fractions.
    """
    fractions = fractions or {"train": 0.6, "calib": 0.2, "test": 0.2}
    names = list(fractions)
    fr = np.array([fractions[n] for n in names], dtype=float)
    if not np.isclose(fr.sum(), 1.0):
        raise ValueError(f"Split fractions must sum to 1, got {fractions}")

    if stratify:
        per_group = df.groupby("group_id")[stratify].nunique()
        if (per_group > 1).any():
            raise ValueError(f"Some groups span several {stratify!r} values; cannot stratify")
        groups = df.drop_duplicates("group_id")[["group_id", stratify]]
    else:
        groups = df.drop_duplicates("group_id")[["group_id"]].assign(_s="all")
        stratify = "_s"

    rng = np.random.default_rng(seed)
    mapping: dict[str, str] = {}
    for _, g in groups.sort_values("group_id").groupby(stratify, sort=True):
        ids = g["group_id"].to_numpy()
        ids = ids[rng.permutation(len(ids))]
        cuts = np.round(np.cumsum(fr)[:-1] * len(ids)).astype(int)
        for name, part in zip(names, np.split(ids, cuts)):
            for gid in part:
                mapping[gid] = name
    out = df.copy()
    out["split"] = out["group_id"].map(mapping).astype("string")
    return out


@dataclass
class Fold:
    """Row masks for one evaluation round."""
    name: str
    held_out: str | None      # held-out family (None for in-distribution)
    train: np.ndarray         # bool mask: classifier training rows
    calib: np.ndarray         # bool mask: human calibration rows (threshold)
    test: np.ndarray          # bool mask: test rows (human test + AI test)

    def describe(self, df: pd.DataFrame) -> str:
        parts = []
        for k in ("train", "calib", "test"):
            sub = df[getattr(self, k)]
            parts.append(f"{k}: {int((sub.label == 0).sum())} human / {int((sub.label == 1).sum())} AI")
        return f"[{self.name}] " + " | ".join(parts)


def in_distribution_fold(df: pd.DataFrame) -> Fold:
    """Warm-up: all families seen. Train on the train split, test on the test split."""
    human = (df["label"] == 0).to_numpy()
    split = df["split"].to_numpy()
    return Fold(
        name="in_distribution", held_out=None,
        train=(split == "train"),
        calib=human & (split == "calib"),
        test=(split == "test"),
    )


def lofo_folds(df: pd.DataFrame, families: list[str] | None = None,
               test_pool: tuple[str, ...] = ("calib", "test")) -> list[Fold]:
    """Leave-one-family-out folds.

    For held-out family F:
      train = human train + AI train-split rows of all other families
      calib = human calib rows (threshold only)
      test  = human test + AI rows of F whose group is in `test_pool`
    With the default test_pool=("calib","test") no test group is ever used for
    training, and the calib groups only contribute *human* texts to the threshold.
    """
    human = (df["label"] == 0).to_numpy()
    split = df["split"].to_numpy()
    fam = df["family"].to_numpy()
    if families is None:
        families = sorted(set(fam[~human]))
    folds = []
    for F in families:
        ai_F = (~human) & (fam == F)
        folds.append(Fold(
            name=f"lofo_{F}", held_out=F,
            train=(split == "train") & (human | ((~human) & (fam != F))),
            calib=human & (split == "calib"),
            test=(human & (split == "test")) | (ai_F & np.isin(split, list(test_pool))),
        ))
    return folds
