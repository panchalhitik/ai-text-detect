"""Feature extraction (GPU). Resumable: re-run the same command after a disconnect.

Example:
    python scripts/extract.py --config configs/midterm_raid_qwen3.yaml
    python scripts/extract.py --config configs/midterm_raid_qwen3.yaml --limit 200   # timing run
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from detect.config import load_config, parse_overrides
from detect.features import extract_features
from detect.utils import set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="Extract only N random texts into a separate *_limitN folder (timing run)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", nargs="*", default=[], help="Overrides, e.g. scorer.batch_size=8")
    args = ap.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    set_seed(cfg["seed"])
    sc = cfg["scorer"]
    df = pd.read_parquet(cfg["paths"]["dataset"])
    out = Path(cfg["paths"]["features_dir"]) / sc["name"]
    if args.limit:
        out = out.with_name(f"{out.name}_limit{args.limit}")
    extract_features(
        df, sc, out,
        max_tokens=cfg["data"]["max_tokens"],
        batch_size=sc.get("batch_size", 16),
        shard_size=sc.get("shard_size", 512),
        stat_chunk=sc.get("stat_chunk", 4),
        device=args.device,
        limit=args.limit,
        cache_dtype=sc.get("cache_dtype", "float32"),
    )
    print(f"[extract] done -> {out}")


if __name__ == "__main__":
    main()
