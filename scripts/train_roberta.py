"""Fine-tune roberta-base per fold and write its scores (GPU; Colab or Kaggle). Resumable.

Examples:
    python scripts/train_roberta.py --config configs/phase3_roberta.yaml
    python scripts/train_roberta.py --config configs/phase3_roberta.yaml --plan
    python scripts/train_roberta.py --config configs/phase3_roberta.yaml \
        --folds in_distribution --set roberta.max_train_texts=800 roberta.epochs=1 \
        --out /content/drive/MyDrive/ai-text-detect/roberta/_timing
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from detect.config import load_config, parse_overrides
from detect.data.schema import validate
from detect.data.splits import in_distribution_fold, lofo_folds
from detect.roberta import fold_plan, run_roberta
from detect.utils import set_seed, write_run_metadata


def build_folds(data: pd.DataFrame, cfg) -> list:
    ev = cfg["eval"]
    pool = tuple(ev.get("lofo_test_pool", ("calib", "test")))
    folds = [in_distribution_fold(data)]
    folds += [lofo_folds(data, [fam], test_pool=pool)[0] for fam in ev["lofo_families"]]
    return folds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", nargs="+", default=None, help="Fold names (default: all)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default=None, help="Output folder (default: paths.roberta_dir)")
    ap.add_argument("--plan", action="store_true", help="Only print the sizes per fold")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    set_seed(cfg["seed"])
    paths, rcfg = cfg["paths"], cfg["roberta"]
    data = validate(pd.concat([pd.read_parquet(p) for p in paths.get("datasets")
                               or [paths["dataset"]]], ignore_index=True), require_split=True)
    if data["uid"].duplicated().any():
        raise SystemExit("Duplicate uids across datasets")
    folds = build_folds(data, cfg)
    if args.folds:
        unknown = set(args.folds) - {f.name for f in folds}
        if unknown:
            raise SystemExit(f"Unknown folds {sorted(unknown)}; have {[f.name for f in folds]}")
        folds = [f for f in folds if f.name in args.folds]
    seeds = args.seeds if args.seeds is not None else list(rcfg.get("seeds", [0]))

    if args.plan:
        for f in folds:
            p = fold_plan(data, f, rcfg, seeds[0])
            print(f"{f.name:16s} train {int(p['train'].sum()):5d} | val {int(p['val'].sum()):5d}"
                  f" | score {int(p['score'].sum()):5d}")
        return

    out = Path(args.out or paths["roberta_dir"])
    run_roberta(data, folds, rcfg, out, seeds=seeds)
    write_run_metadata(out, cfg, extra={"folds": [f.name for f in folds], "seeds": seeds},
                       name="run_meta.json")
    print(f"[train_roberta] done -> {out}")


if __name__ == "__main__":
    main()
