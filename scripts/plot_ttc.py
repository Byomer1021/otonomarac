"""README'deki sure grafigini cizer: soylenen surenin gercege orani, v1 ve v2.

Test suruslerinin tablosundan calisir, `kitti_score.py` ile ayni gozlemler.
Iki panelin dikey ekseni ortak. v1'in hem ne kadar az konustugu hem de
konustugunda ne kadar kisa soyledigi ayni resimde gorunuyor.

Kullanim:
    python scripts/plot_ttc.py        # docs/assets/ttc-error.png
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from kitti_score import ROOT, replay  # noqa: E402

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = {"v1": ("Version 1: distance read from the contact row", "#a3a3a3"),
          "v2": ("Version 2: growth of the box", "#257de0")}
EDGES = np.linspace(0, 2, 41)


def main() -> int:
    rows = [r for r in replay("test") if r["rate"] == r["rate"] and r["rate"] > 0.1]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11})
    figure, axes = plt.subplots(2, 1, figsize=(9, 5.4), dpi=160, sharex=True, sharey=True)
    for axis, (key, (title, color)) in zip(axes, SERIES.items()):
        ratio = np.array([r[f"ttc_{key}"] * r["rate"] for r in rows if r[f"ttc_{key}"] == r[f"ttc_{key}"]])
        inside = np.mean(np.abs(ratio - 1) < 0.2)
        count, _ = np.histogram(np.clip(ratio, 0, 1.999), EDGES)
        axis.axvspan(0.8, 1.2, color="#f1f1f1", lw=0)
        axis.bar(EDGES[:-1], count, width=np.diff(EDGES) * 0.88, align="edge", color=color, zorder=2)
        axis.axvline(1, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), zorder=3)
        axis.set_title(title, loc="left", fontsize=11.5, color=INK, fontweight="bold", pad=6)
        axis.text(0.995, 0.93, f"{len(ratio):,} times given for {len(rows):,} observations\n"
                               f"{100 * inside:.0f}% within a fifth of the truth",
                  transform=axis.transAxes, ha="right", va="top", color=INK, linespacing=1.5,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 3})
        axis.grid(axis="y", color=GRID, lw=1)
        axis.set_axisbelow(True)
        axis.tick_params(colors=SOFT, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#c9c9c9")
        axis.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    axes[0].text(1.01, axes[0].get_ylim()[1] * 0.55, "exact", color=SOFT, ha="left")
    axes[1].set_xlim(0, 2)
    axes[1].set_xticks([0, 0.4, 0.8, 1, 1.2, 1.6, 2], ["0", "0.4", "0.8", "1", "1.2", "1.6", "2 or more"])
    axes[1].set_xlabel("time said / true time (laser)", color=SOFT, labelpad=8)
    figure.text(0.012, 0.5, "observations", rotation=90, va="center", color=SOFT)
    figure.tight_layout(rect=(0.025, 0, 1, 1), h_pad=1.6)
    target = ROOT / "docs" / "assets" / "ttc-error.png"
    figure.savefig(target, facecolor="white")
    print(f"-> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
