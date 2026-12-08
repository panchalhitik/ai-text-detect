"""Classifiers, thresholds and metrics from cached features (laptop, CPU).

Example:
    python scripts/train_eval.py --config configs/midterm_raid_qwen3.yaml
"""

from __future__ import annotations

import argparse
import functools
from pathlib import Path

import pandas as pd

from detect.config import load_config, parse_overrides
from detect.data.schema import validate
from detect.data.splits import in_distribution_fold, lofo_folds
from detect.evaluate import load_features, run_experiment
from detect.utils import set_seed, write_run_metadata


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--features", default=None,
                    help="Feature folder (default: <features_dir>/<scorer.name>)")
    ap.add_argument("--out", default=None, help="Results folder (default: paths.results_dir)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="Evaluate only texts that have features (for partial/dry runs)")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    set_seed(cfg["seed"])
    # One or several datasets (e.g. RAID + self-generated), each with its own feature folder
    paths = cfg["paths"]
    dataset_paths = paths.get("datasets") or [paths["dataset"]]
    data = validate(pd.concat([pd.read_parquet(p) for p in dataset_paths], ignore_index=True),
                    require_split=True)
    if args.features:
        feat_dirs = [Path(args.features)]
    else:
        feat_dirs = [Path(p) for p in paths.get("feature_dirs")
                     or [Path(paths["features_dir"]) / cfg["scorer"]["name"]]]
    feats = pd.concat([load_features(d) for d in feat_dirs], ignore_index=True)
    if feats["uid"].duplicated().any():
        raise SystemExit("The same text appears in several feature folders")
    feat_dir = ", ".join(map(str, feat_dirs))
    # Splits must agree per group across datasets (self-generated texts inherit RAID's split)
    if (data.groupby("group_id")["split"].nunique() > 1).any():
        raise SystemExit("A group_id has different splits in different datasets")
    missing = set(data["uid"]) - set(feats["uid"])
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} of {len(data)} texts have no features in {feat_dir}. "
                         "Finish extraction or pass --allow-missing.")

    ev = cfg["eval"]
    pool = tuple(ev.get("lofo_test_pool", ("calib", "test")))
    folds = [in_distribution_fold]
    for fam in ev["lofo_families"]:
        folds.append(lambda d, fam=fam: lofo_folds(d, [fam], test_pool=pool)[0])

    out = run_experiment(data, feats, cfg, folds)
    out_dir = Path(args.out or cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out["metrics"].to_csv(out_dir / "metrics.csv", index=False)
    out["by_model"].to_csv(out_dir / "metrics_by_model.csv", index=False)
    out["coefficients"].to_csv(out_dir / "logreg_coefficients.csv", index=False)
    out["cv"].to_csv(out_dir / "logreg_cv.csv", index=False)
    out["paired"].to_csv(out_dir / "paired_tpr_differences.csv", index=False)
    write_run_metadata(out_dir, cfg, extra={
        "features_dir": str(feat_dir), "n_texts_evaluated": out["n_rows_evaluated"],
        "n_texts_in_dataset": len(data), "missing_features": len(missing)})
    cols = ["held_out", "detector", "tpr", "fpr", "auroc", "tpr_at_fpr_roc", "n_ai"]
    print(out["metrics"][cols].round(3).to_string(index=False))
    print(f"[train_eval] -> {out_dir}")


if __name__ == "__main__":
    main()
