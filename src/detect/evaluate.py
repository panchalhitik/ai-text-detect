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
