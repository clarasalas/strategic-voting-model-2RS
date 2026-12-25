"""Map of regimes: every share of leavers and followers. Reads results/phase_map.csv.

    python figures/regimes.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "results/phase_map.csv")
t = t[t.block == "map"]
PANELS = [("right on average", "Polls right on average"), ("3rd -2", "3rd understated by 2"), ("2nd +4", "2nd overstated by 4")]
GAIN = LinearSegmentedColormap.from_list("gain", ["#b5400f", "#eb6834", "#f0efec", "#2a78d6", "#123f78"])
STABLE = LinearSegmentedColormap.from_list("stable", ["#f4f2fb", "#9085e9", "#2f2473"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none"})
fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.4), sharex=True, sharey=True, layout="constrained")
ROWS = [("performance", GAIN, TwoSlopeNorm(0, -15, 40), "Part of the possible\ngain obtained, %"),
        ("stability", STABLE, plt.Normalize(30, 100), "Two replays give the\nsame runoff, %")]
x = np.arange(0, 101, 10)
for row, (col, cmap, norm, label) in zip(axes, ROWS):
    for ax, (error, title) in zip(row, PANELS):
        s = t[t.error == error]
        z = s.pivot(index="leavers", columns="followers", values=col).to_numpy()
        im = ax.pcolormesh(x, x, z, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
        gain = s.pivot(index="leavers", columns="followers", values="performance").to_numpy()
        ax.contour(x, x, gain, levels=[0], colors="#1a1a1a", linewidths=1.6)
        ax.set(aspect="equal", xticks=range(0, 101, 20), yticks=range(0, 101, 20))
        for side in ax.spines.values():
            side.set_visible(False)
        if col == "performance":
            ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    row[0].set_ylabel("Leavers, % of voters")
    fig.colorbar(im, ax=row, label=label, shrink=.85)
for ax in axes[1]:
    ax.set_xlabel("Followers, % of voters")
for f in ("figures/regimes.pdf", "figures/regimes.png", "docs/regimes.svg"):
    fig.savefig(ROOT / f, dpi=200)
