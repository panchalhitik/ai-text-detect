"""Build the RAID subset Parquet (laptop, CPU).

Example:
    python scripts/prepare_data.py --config configs/midterm_raid_qwen3.yaml --inventory
    python scripts/prepare_data.py --config configs/midterm_raid_qwen3.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from detect.config import load_config, parse_overrides
from detect.data import raid
from detect.utils import set_seed, write_run_metadata


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--inventory", action="store_true",
                    help="Only count rows per model/domain/decoding/penalty/attack and exit")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    set_seed(cfg["seed"])
    rc = cfg["data"]["raid"]
    csv_path = raid.download(rc["url"], Path(cfg["paths"]["raid_cache"]) / Path(rc["url"]).name)
    out_path = Path(cfg["paths"]["dataset"])

    if args.inventory:
        inv = raid.inventory(csv_path)
        inv_path = out_path.parent / "raid_inventory.csv"
        inv_path.parent.mkdir(parents=True, exist_ok=True)
        inv.to_csv(inv_path, index=False)
        print(inv.to_string(index=False))
        print(f"[prepare] inventory -> {inv_path}")
        return

    df = raid.build_subset(cfg, csv_path, report_path=out_path.with_suffix(".report.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    write_run_metadata(out_path.parent, cfg, extra={"dataset": str(out_path), "rows": len(df)},
                       name=out_path.stem + ".run_meta.json")
    print(df.groupby(["model", "split"]).size().unstack(fill_value=0))
    print(f"[prepare] {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
