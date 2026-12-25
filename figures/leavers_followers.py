"""Leavers against followers in close races (cases B to D), noisy polls (n = 1000), margin at 3 points.

    python figures/leavers_followers.py      # reads results/leavers_followers.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "results/leavers_followers.csv")
t = t[(t.block == "grid") & (t.case != "A")].groupby(["error", "leavers", "followers"]).second_out.mean()
PANELS = [("right on average", "Polls right on average"), ("3rd -2", "3rd understated by 2"),
          ("2nd +2", "2nd overstated by 2"), ("2nd +4", "2nd overstated by 4")]
SHADES = {0: "#9ab8d8", 0.1: "#f3b08f", 0.2: "#eb6834", 0.3: "#8f3410"}
MARKERS = {0: "o", 0.1: "s", 0.2: "^", 0.3: "D"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.5), sharey=True)
for ax, (error, title) in zip(axes, PANELS):
    ax.axhline(t[error, 0, 0], color="#5f6368", lw=1, ls=(0, (4, 3)))
    for p, colour in SHADES.items():
        x = t[error, p]
        ax.plot(100 * x.index, x, color=colour, marker=MARKERS[p], ms=5.5, lw=1.8, label=f"{100 * p:.0f}%", clip_on=False)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set(xlim=(-1, 31), ylim=(0, 100), xticks=[0, 10, 20, 30])
    ax.grid(color="#ececea", lw=.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("The 2nd misses the runoff,\n% of simulated campaigns")
fig.supxlabel("Followers, % of voters", fontsize=10, y=0.17)
fig.legend(*axes[0].get_legend_handles_labels(), title="Voters willing to leave:", loc="lower center", ncol=4, frameon=False,
           fontsize=9, title_fontsize=9)
fig.tight_layout(rect=(0, 0.15, 1, 1))
for f in ("figures/leavers_followers.pdf", "figures/leavers_followers.png", "docs/leavers_followers.svg"):
    fig.savefig(ROOT / f, dpi=200)
