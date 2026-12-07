"""The experiment driver on synthetic features: all folds x detectors produce sane outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from detect.config import load_config
from detect.data.splits import assign_group_splits, in_distribution_fold, lofo_folds
from detect.evaluate import run_experiment

from test_splits import synthetic

ROOT = Path(__file__).resolve().parents[1]


def test_run_experiment_on_synthetic_features():
    cfg = load_config(ROOT / "configs" / "midterm_raid_qwen3.yaml",
                      {"eval": {"n_bootstrap": 20, "lofo_families": ["GPT", "Llama", "Mistral"]}})
    data = assign_group_splits(synthetic(800), seed=0)
    rng = np.random.default_rng(0)
    ai = data["label"].to_numpy() == 1
    feats = data[["uid"]].copy()
    for f in ("mean_logp", "mean_logrank", "mean_entropy", "burstiness", "binoculars"):
        feats[f] = rng.normal(size=len(data)) + 1.5 * ai * rng.choice([-1, 1])
    feats["binoculars_score"] = -feats["binoculars"]
    feats["fast_detectgpt"] = rng.normal(size=len(data)) + 2.0 * ai
    folds = [in_distribution_fold] + [
        (lambda d, F=F: lofo_folds(d, [F])[0]) for F in cfg["eval"]["lofo_families"]]
    out = run_experiment(data, feats, cfg, folds)
    m = out["metrics"]
    assert len(m) == 4 * 3
    assert set(m["detector"]) == {"hybrid_logreg", "binoculars", "fast_detectgpt"}
    assert (m["fpr"] < 0.05).all()
    fdg = m[m.detector == "fast_detectgpt"]
    assert (fdg["auroc"] > 0.85).all()
    assert (m["tpr_ci_low"] <= m["tpr"]).all() and (m["tpr"] <= m["tpr_ci_high"]).all()
    assert set(out["coefficients"]["feature"]) == set(cfg["eval"]["detectors"]["hybrid_logreg"]["features"])
    # per-generator breakdown inside the GPT fold covers both GPT models
    gpt = out["by_model"][(out["by_model"].fold == "lofo_GPT") & (out["by_model"].detector == "binoculars")]
    assert set(gpt["model"]) == {"chatgpt", "gpt4"}
