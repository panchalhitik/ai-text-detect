"""Clean and filter raw generations into the self-generated dataset (CPU; Colab or laptop).

Example:
    python scripts/build_selfgen.py --config configs/phase2_selfgen.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from detect.config import load_config
from detect.data.selfgen import build_selfgen_dataset, clean_generation
from detect.generate import load_generations
from detect.utils import write_run_metadata


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--generator", nargs="+", default=None,
                    help="Only these generator keys (default: all in selfgen.generators)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="Build even if a generator has not finished all prompts")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sg, dc = cfg["selfgen"], cfg["data"]
    prompts = pd.read_parquet(cfg["paths"]["selfgen_prompts"])

    raws = []
    for name in args.generator or list(sg["generators"]):
        g = load_generations(Path(cfg["paths"]["selfgen_raw"]) / name)
        if len(g) < len(prompts) and not args.allow_partial:
            raise SystemExit(f"{name}: only {len(g)}/{len(prompts)} generations. "
                             "Finish generation or pass --allow-partial.")
        raws.append(g)
    raw = pd.concat(raws, ignore_index=True)
    # share of texts that ended on their own (EOS) instead of at max_new_tokens
    report = {"share_finished": raw.groupby("model")["finished"].mean().round(3).to_dict()}
    df = build_selfgen_dataset(raw, prompts, cfg["families"], dc["tokenizer"],
                               dc["min_tokens"], dc["max_tokens"], report=report)
    out = Path(cfg["paths"]["dataset"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2, default=int),
                                               encoding="utf-8")
    write_run_metadata(out.parent, cfg, extra={"dataset": str(out), "rows": len(df)},
                       name=out.stem + ".run_meta.json")
    # Random raw vs. cleaned samples per generator, for reading by eye before extraction
    sample = raw.merge(prompts[["prompt_id", "domain", "title"]], on="prompt_id")
    lines = ["# Self-generated samples (raw -> cleaned)\n"]
    for m, g in sample.groupby("model"):
        for _, r in g.sample(n=min(6, len(g)), random_state=0).iterrows():
            lines += [f"## {m} | {r['domain']} | {r['title']}\n", "Raw:", "```",
                      r["generation"][:700], "```", "Cleaned:", "```",
                      clean_generation(r["generation"], r["title"])[:700], "```\n"]
    out.with_suffix(".samples.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2, default=int))
    print(f"[build_selfgen] {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
