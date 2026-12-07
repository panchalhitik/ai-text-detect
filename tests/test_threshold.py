"""Threshold calibration on human texts only, and the metrics."""

from __future__ import annotations

import numpy as np
import pytest

from detect.classify import calibrate_threshold, predict_ai
from detect.evaluate import evaluate_scores, metrics_at_threshold, tpr_at_fpr_roc


@pytest.mark.parametrize("n", [1000, 2000, 10000])
def test_exactly_one_percent_of_calibration_humans_above_threshold(n):
    scores = np.random.default_rng(n).normal(size=n)
    thr = calibrate_threshold(scores, 0.01)
    assert predict_ai(scores, thr).sum() == n // 100
    assert thr == np.percentile(scores, 99)


def test_threshold_rejects_bad_input():
    with pytest.raises(ValueError):
        calibrate_threshold(np.array([]))
    with pytest.raises(ValueError):
        calibrate_threshold(np.array([0.0, np.nan]))


def test_metrics_on_separable_and_overlapping_scores():
    rng = np.random.default_rng(0)
    h_cal, h_test = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    ai = rng.normal(3, 1, 5000)
    y = np.r_[np.zeros(5000), np.ones(5000)]
    s = np.r_[h_test, ai]
    res = evaluate_scores(h_cal, y, s, n_boot=200)
    # Same distribution for calibration and test humans -> actual FPR close to 1%
    assert 0.005 < res["fpr"] < 0.015
    # TPR at the 99th percentile of N(0,1) (2.326) for N(3,1) is P(Z > -0.674) ~= 0.75
    assert res["tpr"] == pytest.approx(0.75, abs=0.03)
    assert res["tpr_at_fpr_roc"] == pytest.approx(res["tpr"], abs=0.05)
    assert res["tpr_ci_low"] <= res["tpr"] <= res["tpr_ci_high"]
    assert res["auroc_ci_low"] <= res["auroc"] <= res["auroc_ci_high"]
    assert res["auroc"] > 0.95


def test_tpr_at_fpr_roc_perfect_and_random():
    y = np.r_[np.zeros(100), np.ones(100)]
    assert tpr_at_fpr_roc(y, np.r_[np.zeros(100), np.ones(100)]) == 1.0
    m = metrics_at_threshold(y, np.r_[np.zeros(100), np.ones(100)], 0.5)
    assert m["tpr"] == 1.0 and m["fpr"] == 0.0


def test_paired_tpr_difference():
    from detect.evaluate import paired_tpr_difference
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(2000)]
    a = np.r_[rng.normal(0, 1, 500), rng.normal(3, 1, 2000)]
    b = a - 1.0 * (y == 1)                     # b is a strictly weaker copy of a on AI texts
    r = paired_tpr_difference(y, a, 2.33, b, 2.33, n_boot=300)
    assert r["diff"] > 0 and r["ci_low"] > 0 and r["p_two_sided"] < 0.01
    same = paired_tpr_difference(y, a, 2.33, a, 2.33, n_boot=50)
    assert same["diff"] == 0 and same["p_two_sided"] == 1.0
