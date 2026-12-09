"""Figures for the report (static, light mode, for slides and PDF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical slots in fixed order (validated: CVD dE >= 12.6 adjacent; contrast relief
# is provided by the results table that accompanies every chart).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

DETECTOR_LABELS = {
    "hybrid_logreg": "Hybrid (5 features + LR)",
    "binoculars": "Binoculars",
    "fast_detectgpt": "Fast-DetectGPT",
    "roberta": "RoBERTa (fine-tuned)",
}


def tpr_bar_chart(metrics: pd.DataFrame, out_base: str | Path, title: str,
                  target_fpr: float = 0.01) -> list[Path]:
    """Grouped bars: x = held-out family, series = detector, y = TPR at the calibrated
    threshold, error bars = 95% bootstrap CI. Writes PNG and PDF."""
    groups = list(dict.fromkeys(metrics["held_out"]))
    dets = list(dict.fromkeys(metrics["detector"]))
    n = len(dets)
    width = 0.8 / n
    gap = 0.012                       # visible surface gap between adjacent bars
    x = np.arange(len(groups))

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for i, d in enumerate(dets):
        sub = metrics[metrics["detector"] == d].set_index("held_out").reindex(groups)
        pos = x - 0.4 + width * (i + 0.5)
        tpr = sub["tpr"].to_numpy()
        err = np.vstack([tpr - sub["tpr_ci_low"].to_numpy(), sub["tpr_ci_high"].to_numpy() - tpr])
        ax.bar(pos, tpr, width - 2 * gap, color=SERIES[i], label=DETECTOR_LABELS.get(d, d),
               zorder=3)
        ax.errorbar(pos, tpr, yerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2.5,
                    zorder=4)

    ax.set_xticks(x, groups, color=TEXT)
    ax.set_ylim(0, 1.08)                      # headroom above 100% for the fold label
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    # The in-distribution warm-up answers a different question than the held-out folds
    indist = [i for i, g in enumerate(groups) if g.startswith("all")]
    if indist and len(groups) > 1:
        sep = indist[-1] + 0.5
        ax.axvline(sep, color=TEXT_2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        ax.text(sep + 0.05, 1.065, "leave-one-family-out →", color=TEXT_2, fontsize=8,
                va="center", ha="left")       # data coords: above the 100% line
    ax.set_ylabel(f"TPR at {target_fpr:.0%} FPR (human-calibrated)", color=TEXT)
    ax.set_xlabel("Held-out generator family", color=TEXT)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=TEXT_2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.legend(frameon=False, ncol=n, loc="upper left", bbox_to_anchor=(0, -0.16),
              labelcolor=TEXT)
    fig.tight_layout()
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = out_base.with_suffix(f".{ext}")
        fig.savefig(p, facecolor=SURFACE, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths
