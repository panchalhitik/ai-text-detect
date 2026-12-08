"""Self-generated texts (GPU), resumable. Re-run the same command after a disconnect.

Examples:
    python scripts/generate.py --config configs/phase2_selfgen.yaml --generator gemma-3-1b-it --limit 64
    python scripts/generate.py --config configs/phase2_selfgen.yaml --generator gemma-3-1b-it
    python scripts/generate.py --config configs/phase2_selfgen.yaml --all
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import pandas as pd

from detect.config import load_config, parse_overrides
from detect.data.selfgen import build_prompts
from detect.generate import generate_resumable
from detect.utils import set_seed


def prompts_for(cfg) -> pd.DataFrame:
    """Build the prompt table once and keep it on disk, so every generator uses the same one."""
    path = Path(cfg["paths"]["selfgen_prompts"])
    if path.exists():
        return pd.read_parquet(path)
    base = pd.read_parquet(cfg["paths"]["base_dataset"])
    p = build_prompts(base, cfg["selfgen"])
    path.parent.mkdir(parents=True, exist_ok=True)
    p.to_parquet(path, index=False)
    print(f"[generate] wrote {len(p)} prompts -> {path}")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--generator", nargs="+", help="Generator key(s) from selfgen.generators")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="Timing run: N random prompts into a separate *_limitN folder")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    sg = cfg["selfgen"]
    set_seed(sg["seed"])
    prompts = prompts_for(cfg)
    names = list(sg["generators"]) if args.all else args.generator
    for name in names:
        if name not in sg["generators"]:
            raise SystemExit(f"Unknown generator {name!r}; choose from {list(sg['generators'])}")
        out = Path(cfg["paths"]["selfgen_raw"]) / name
        if args.limit:
            out = out.with_name(f"{name}_limit{args.limit}")
        generate_resumable(prompts, name, sg["generators"][name], out, sg["sampling"],
                           shard_size=sg["shard_size"], limit=args.limit, seed=sg["seed"],
                           device=args.device)
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"[generate] {name} done -> {out}")


if __name__ == "__main__":
    main()
