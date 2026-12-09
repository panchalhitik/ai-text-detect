"""Metrics: TPR at the calibrated threshold, actual FPR, AUROC, TPR@FPR from the ROC, bootstrap CIs."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from .classify import calibrate_threshold


def tpr_at_fpr_roc(y: np.ndarray, scores: np.ndarray, fpr: float = 0.01) -> float:
    """Sanity-check metric: highest TPR on the test ROC curve with FPR <= fpr."""
    f, t, _ = roc_curve(y, scores)
    ok = f <= fpr + 1e-12
    return float(t[ok].max()) if ok.any() else 0.0


def metrics_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float,
                         target_fpr: float = 0.01) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    s = np.asarray(scores, dtype=float)
    flagged = s > threshold
    return {
        "tpr": float(flagged[y == 1].mean()),          # main metric: TPR at the calibrated threshold
        "fpr": float(flagged[y == 0].mean()),          # actual FPR on human test texts
        "auroc": float(roc_auc_score(y, s)),
        "tpr_at_fpr_roc": tpr_at_fpr_roc(y, s, target_fpr),
        "threshold": float(threshold),
        "n_human": int((y == 0).sum()),
        "n_ai": int((y == 1).sum()),
    }


def bootstrap_ci(y: np.ndarray, scores: np.ndarray, threshold: float, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> dict[str, tuple[float, float]]:
    """Percentile CIs for TPR (at the fixed calibrated threshold), FPR and AUROC.

    Human and AI test texts are resampled separately, keeping class sizes fixed.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    s = np.asarray(scores, dtype=float)
    h, a = s[y == 0], s[y == 1]
    yb = np.r_[np.zeros(len(h), int), np.ones(len(a), int)]
    tpr, fpr, auc = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        hb = h[rng.integers(0, len(h), len(h))]
        ab = a[rng.integers(0, len(a), len(a))]
        tpr[i] = (ab > threshold).mean()
        fpr[i] = (hb > threshold).mean()
        auc[i] = roc_auc_score(yb, np.r_[hb, ab])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {k: tuple(float(x) for x in np.percentile(v, q))
            for k, v in {"tpr": tpr, "fpr": fpr, "auroc": auc}.items()}


def evaluate_scores(calib_human_scores: np.ndarray, y_test: np.ndarray, test_scores: np.ndarray,
                    target_fpr: float = 0.01, n_boot: int = 1000, seed: int = 0) -> dict:
    """Full protocol for one detector on one fold: calibrate on humans, evaluate on test."""
    thr = calibrate_threshold(calib_human_scores, target_fpr)
    res = metrics_at_threshold(y_test, test_scores, thr, target_fpr)
    if n_boot:
        ci = bootstrap_ci(y_test, test_scores, thr, n_boot=n_boot, seed=seed)
        for k, (lo, hi) in ci.items():
            res[f"{k}_ci_low"], res[f"{k}_ci_high"] = lo, hi
    return res


# --------------------------------------------------------------------------------------
# Experiment driver: detectors x folds
# --------------------------------------------------------------------------------------

def load_features(features_dir) -> "pd.DataFrame":
    """Per-text features computed at extraction time (float32), one row per uid.

    Columns: uid, n_tokens, the 5 core features and the zero-shot scores.
    """
    from pathlib import Path

    import pyarrow.parquet as pq

    files = sorted((Path(features_dir) / "shards").glob("shard_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No feature shards in {features_dir}")
    cols = None
    frames = []
    for f in files:
        names = pq.read_schema(f).names
        cols = ["uid", "n_tokens"] + [c for c in names if c.startswith("f32_")]
        frames.append(pq.read_table(f, columns=cols).to_pandas())
    import pandas as pd
    df = pd.concat(frames, ignore_index=True)
    return df.rename(columns={c: c[4:] for c in df.columns if c.startswith("f32_")})


def _detector_logreg(df, fold, dcfg: dict, seed: int):
    from .classify import make_logreg, standardized_coefficients, tune_logreg_C
    feats = list(dcfg["features"])
    X = df[feats].to_numpy(dtype=float)
    y = df["label"].to_numpy()
    tr = fold.train
    C, cv_scores = tune_logreg_C(X[tr], y[tr], df["group_id"].to_numpy()[tr],
                                 Cs=tuple(dcfg.get("Cs", (0.01, 0.1, 1.0, 10.0, 100.0))),
                                 class_weight=dcfg.get("class_weight", "balanced"), seed=seed)
    model = make_logreg(C, dcfg.get("class_weight", "balanced"), seed).fit(X[tr], y[tr])
    # decision_function is monotone in the probability and avoids saturation at 0/1
    scores = model.decision_function(X)
    info = {"C": C, "cv_auroc": cv_scores,
            "coefficients": standardized_coefficients(model, feats)}
    return scores, info


def _detector_score(df, fold, dcfg: dict, seed: int):
    return dcfg.get("sign", 1.0) * df[dcfg["column"]].to_numpy(dtype=float), {}


_EXTERNAL_CACHE: dict = {}


def _detector_external(df, fold, dcfg: dict, seed: int):
    """Scores computed elsewhere per fold (e.g. the fine-tuned RoBERTa, trained on GPU).
    Reads <path>/scores/*.parquet (uid, fold, seed, score); every calibration and test row
    of the fold must have a score."""
    from .roberta import load_scores
    path = str(dcfg["path"])
    if path not in _EXTERNAL_CACHE:
        _EXTERNAL_CACHE[path] = load_scores(path)
    s = _EXTERNAL_CACHE[path]
    k = dcfg.get("seed", 0)
    sub = s[(s["fold"] == fold.name) & (s["seed"] == k)].set_index("uid")["score"]
    scores = df["uid"].map(sub).to_numpy(dtype=float)
    missing = int(np.isnan(scores[fold.calib | fold.test]).sum())
    if missing:
        raise ValueError(f"{missing} calibration/test texts of {fold.name} have no score "
                         f"(seed {k}) in {path}")
    return scores, {}


def _detector_ngram(df, fold, dcfg: dict, seed: int):
    """Supervised surface baseline: TF-IDF n-grams + logistic regression, fitted on the
    fold's training rows only (vocabulary included). Used as a diagnostic: how far a plain
    text classifier gets on the same folds, i.e. how separable the texts are on surface form.
    C is fixed (no tuning) to keep it a cheap reference point."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    text = df["text"]
    tr = fold.train
    vec = TfidfVectorizer(analyzer=dcfg.get("analyzer", "char"),
                          ngram_range=tuple(dcfg.get("ngram_range", (1, 4))),
                          max_features=int(dcfg.get("max_features", 200_000)),
                          sublinear_tf=True, lowercase=bool(dcfg.get("lowercase", False)))
    X_tr = vec.fit_transform(text[tr])
    model = LogisticRegression(C=float(dcfg.get("C", 10.0)), max_iter=2000,
                               class_weight=dcfg.get("class_weight", "balanced"),
                               random_state=seed).fit(X_tr, df["label"].to_numpy()[tr])
    scores = np.full(len(df), np.nan)
    use = fold.train | fold.calib | fold.test
    scores[use] = model.decision_function(vec.transform(text[use]))
    return scores, {"C": float(dcfg.get("C", 10.0))}


DETECTORS = {"logreg": _detector_logreg, "score": _detector_score,
             "external": _detector_external, "ngram": _detector_ngram}


def paired_tpr_difference(y: np.ndarray, s_a: np.ndarray, thr_a: float, s_b: np.ndarray,
                          thr_b: float, n_boot: int = 1000, alpha: float = 0.05,
                          seed: int = 0) -> dict[str, float]:
    """TPR(a) - TPR(b) at each detector's own calibrated threshold, with a paired bootstrap:
    the same resampled AI test texts are used for both detectors. Calibration thresholds stay
    fixed (as in `bootstrap_ci`). p_two_sided = 2 * min(P(diff <= 0), P(diff >= 0))."""
    rng = np.random.default_rng(seed)
    ai = np.asarray(y).astype(int) == 1
    fa = np.asarray(s_a)[ai] > thr_a
    fb = np.asarray(s_b)[ai] > thr_b
    d = fa.astype(float) - fb.astype(float)
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_two_sided": float(min(1.0, p))}


def run_experiment(data: "pd.DataFrame", feats: "pd.DataFrame", cfg: dict, folds) -> dict:
    """Run every configured detector on every fold. Returns DataFrames of results.

    Detectors with `diagnostic: true` (e.g. a length-only baseline) are evaluated the same
    way but flagged, so reports can keep them out of the main table.
    """
    import pandas as pd

    ev = cfg["eval"]
    df = data.merge(feats, on="uid", how="inner", validate="one_to_one").reset_index(drop=True)
    rows, by_model, coefs, cvs, paired = [], [], [], [], []
    ref = ev.get("paired_reference")      # e.g. "hybrid_logreg": compared with every other
    for fold_fn in folds:
        fold = fold_fn(df)
        print(fold.describe(df), flush=True)
        y_test = df["label"].to_numpy()[fold.test]
        fold_scores = {}
        for dname, dcfg in ev["detectors"].items():
            scores, info = DETECTORS[dcfg["type"]](df, fold, dcfg, cfg["seed"])
            if not np.isfinite(scores[fold.calib | fold.test]).all():
                raise ValueError(f"Non-finite scores for detector {dname} on {fold.name}")
            res = evaluate_scores(scores[fold.calib], y_test, scores[fold.test],
                                  target_fpr=ev["target_fpr"], n_boot=ev["n_bootstrap"],
                                  seed=cfg["seed"])
            fold_scores[dname] = (scores[fold.test], res["threshold"])
            rows.append({"fold": fold.name, "held_out": fold.held_out or "all (in-dist.)",
                         "detector": dname, "diagnostic": bool(dcfg.get("diagnostic", False)),
                         **res, "C": info.get("C")})
            # TPR per generator at the same threshold (e.g. chatgpt vs gpt4 inside GPT)
            test_df = df[fold.test]
            for m, g in test_df[test_df.label == 1].groupby("model"):
                s = scores[g.index.to_numpy()]
                by_model.append({"fold": fold.name, "detector": dname, "model": m,
                                 "tpr": float((s > res["threshold"]).mean()), "n": len(g)})
            for f, c in info.get("coefficients", {}).items():
                coefs.append({"fold": fold.name, "detector": dname, "feature": f, "coef": c})
            for C, auc in info.get("cv_auroc", {}).items():
                cvs.append({"fold": fold.name, "detector": dname, "C": C, "cv_auroc": auc,
                            "chosen": C == info.get("C")})
        if ref in fold_scores:
            for other, (s_b, t_b) in fold_scores.items():
                if other == ref or ev["detectors"][other].get("diagnostic"):
                    continue
                s_a, t_a = fold_scores[ref]
                paired.append({"fold": fold.name, "a": ref, "b": other,
                               **paired_tpr_difference(y_test, s_a, t_a, s_b, t_b,
                                                       n_boot=ev["n_bootstrap"],
                                                       seed=cfg["seed"])})
    return {"metrics": pd.DataFrame(rows), "by_model": pd.DataFrame(by_model),
            "coefficients": pd.DataFrame(coefs), "cv": pd.DataFrame(cvs),
            "paired": pd.DataFrame(paired), "n_rows_evaluated": len(df)}
