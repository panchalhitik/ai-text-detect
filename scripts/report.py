"""Results table (CSV + Markdown) and the TPR@1%FPR bar chart from metrics.csv.

Example:
    python scripts/report.py --config configs/midterm_raid_qwen3.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from detect.config import load_config
from detect.plots import DETECTOR_LABELS, tpr_bar_chart


def _ci(v, lo, hi, pct=True):
    f = (lambda z: f"{100 * z:.1f}") if pct else (lambda z: f"{z:.3f}")
    return f"{f(v)} [{f(lo)}, {f(hi)}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default=None, help="Results folder (default: paths.results_dir)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res_dir = Path(args.results or cfg["paths"]["results_dir"])
    m_all = pd.read_csv(res_dir / "metrics.csv")
    diag_mask = m_all["diagnostic"].astype(bool) if "diagnostic" in m_all else False
    m = m_all[~diag_mask].reset_index(drop=True)
    meta = json.loads((res_dir / "run_meta.json").read_text(encoding="utf-8"))

    table = pd.DataFrame({
        "Held-out family": m["held_out"],
        "Detector": m["detector"].map(lambda d: DETECTOR_LABELS.get(d, d)),
        "TPR@1%FPR % [95% CI]": [_ci(*r) for r in m[["tpr", "tpr_ci_low", "tpr_ci_high"]].to_numpy()],
        "AUROC [95% CI]": [_ci(*r, pct=False) for r in m[["auroc", "auroc_ci_low", "auroc_ci_high"]].to_numpy()],
        "Test FPR %": (100 * m["fpr"]).round(2),
        "TPR@1%FPR (ROC) %": (100 * m["tpr_at_fpr_roc"]).round(1),
        "n AI / n human": m["n_ai"].astype(str) + " / " + m["n_human"].astype(str),
    })
    table.to_csv(res_dir / "results_table.csv", index=False)
    sc = cfg["scorer"]
    note = (f"Scorer pair: observer `{sc['observer']}`, performer `{sc['performer']}`. "
            "Threshold = 99th percentile of each detector's scores on human calibration texts. "
            "TPR@1%FPR = TPR at that threshold; 'Test FPR' = actual FPR on human test texts; "
            "'TPR@1%FPR (ROC)' = read off the test ROC curve (sanity check). "
            f"95% CIs: {cfg['eval']['n_bootstrap']} bootstrap resamples of the test set. "
            f"Config fingerprint `{meta.get('config_fingerprint')}`, "
            f"git `{meta['environment'].get('git_commit')}`.")
    (res_dir / "results_table.md").write_text(
        "# Results\n\n" + note + "\n\n" + table.to_markdown(index=False) + "\n", encoding="utf-8")

    by_model = pd.read_csv(res_dir / "metrics_by_model.csv")
    pivot = by_model.pivot_table(index=["fold", "model"], columns="detector", values="tpr")
    (res_dir / "tpr_by_generator.md").write_text(
        "# TPR at the calibrated threshold, per generator\n\n" + (100 * pivot).round(1).to_markdown()
        + "\n", encoding="utf-8")

    extra = []
    paired_path = res_dir / "paired_tpr_differences.csv"
    if paired_path.exists() and paired_path.stat().st_size > 1:
        pr = pd.read_csv(paired_path)
        pr_t = pd.DataFrame({
            "Fold": pr["fold"],
            "Comparison": pr["a"].map(lambda d: DETECTOR_LABELS.get(d, d)) + " - "
                          + pr["b"].map(lambda d: DETECTOR_LABELS.get(d, d)),
            "TPR difference, points [95% CI]": [
                f"{100*d:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"
                for d, lo, hi in pr[["diff", "ci_low", "ci_high"]].to_numpy()],
            "p (two-sided, bootstrap)": pr["p_two_sided"].map(
                lambda p: f"<{1 / cfg['eval']['n_bootstrap']:.3f}" if p == 0 else f"{p:.3f}"),
        })
        extra.append("## Paired comparison (same resampled AI test texts, each detector at its "
                     "own calibrated threshold)\n\n" + pr_t.to_markdown(index=False))
    diag = m_all[diag_mask] if not isinstance(diag_mask, bool) else m_all.iloc[0:0]
    if len(diag):
        d_t = pd.DataFrame({
            "Held-out family": diag["held_out"], "Diagnostic": diag["detector"],
            "TPR@1%FPR %": (100 * diag["tpr"]).round(1), "AUROC": diag["auroc"].round(3),
            "Test FPR %": (100 * diag["fpr"]).round(2)})
        extra.append("## Diagnostics (not detectors of interest)\n\n"
                     + d_t.to_markdown(index=False))
    cv_path = res_dir / "logreg_cv.csv"
    if cv_path.exists() and cv_path.stat().st_size > 1:
        cv = pd.read_csv(cv_path).pivot(index="C", columns="fold", values="cv_auroc")
        extra.append("## Logistic regression: inner group-CV AUROC per C (training rows only)\n\n"
                     + cv.round(4).to_markdown())
    if extra:
        (res_dir / "supplementary.md").write_text(
            "# Supplementary tables\n\n" + "\n\n".join(extra) + "\n", encoding="utf-8")

    paths = tpr_bar_chart(m, res_dir / "tpr_at_1pct_fpr",
                          title=f"Detection of each held-out family at 1% FPR "
                                f"(scorer {sc['name']})",
                          target_fpr=cfg["eval"]["target_fpr"])
    print(table.to_string(index=False))
    print("[report] wrote", res_dir / "results_table.md", *paths)


if __name__ == "__main__":
    main()
