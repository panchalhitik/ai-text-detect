"""Classical-ML part: classifiers on the surprise features, and threshold calibration.

Every detector (hybrid classifiers and zero-shot scores alike) is turned into a
decision the same way: the threshold is the (1 - target_fpr) percentile of its
scores on held-out *human calibration* texts.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def calibrate_threshold(human_calib_scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """threshold = percentile(human_calib_scores, 100 * (1 - target_fpr)); flag if score > threshold."""
    s = np.asarray(human_calib_scores, dtype=float)
    if s.ndim != 1 or len(s) == 0 or not np.isfinite(s).all():
        raise ValueError("Calibration scores must be a non-empty, finite 1-D array")
    return float(np.percentile(s, 100.0 * (1.0 - target_fpr)))


def predict_ai(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Strictly above the threshold = flagged as AI."""
    return np.asarray(scores) > threshold


def make_logreg(C: float = 1.0, class_weight: str | None = "balanced", seed: int = 0) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000,
                                   random_state=seed)),
    ])


def tune_logreg_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  Cs: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0), n_splits: int = 5,
                  class_weight: str | None = "balanced", seed: int = 0) -> tuple[float, dict]:
    """Pick C by group-aware CV (AUROC) on the training rows only.

    `groups` decides the CV folds; pass group_id (or the training families, for a
    leave-one-family-out CV inside the training families). Never sees held-out data.
    """
    from sklearn.metrics import roc_auc_score
    n_splits = min(n_splits, len(np.unique(groups)))
    cv = GroupKFold(n_splits=n_splits)
    scores = {}
    for C in Cs:
        fold_scores = []
        for tr, va in cv.split(X, y, groups):
            if len(np.unique(y[va])) < 2:
                continue
            m = make_logreg(C, class_weight, seed).fit(X[tr], y[tr])
            fold_scores.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        scores[C] = float(np.mean(fold_scores)) if fold_scores else float("nan")
    best = max(scores, key=lambda c: (np.nan_to_num(scores[c], nan=-1), -c))
    return best, scores


def standardized_coefficients(model: Pipeline, feature_names: list[str]) -> dict[str, float]:
    """Coefficients of the logistic regression on standardized features."""
    coef = model.named_steps["clf"].coef_.ravel()
    return dict(zip(feature_names, map(float, coef)))
