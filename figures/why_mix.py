"""How many leavers, how many followers, or both? Reads results/why_mix.csv.

    python figures/why_mix.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "results/why_mix.csv")
PANELS = [("right on average", "Polls right on average"), ("3rd -2", "3rd understated by 2"), ("2nd +4", "2nd overstated by 4")]
SERIES = [("leavers", "Leavers only", "#eb6834", "^"), ("followers", "Followers only", "#4a3aa7", "s"), ("mix", "This share of each", "#1a1a1a", "P")]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False})
fig, axes = plt.subplots(1, 3, figsize=(9, 3.7), sharey=True)
for ax, (error, title) in zip(axes, PANELS):
    ax.axhline(0, color="#5f6368", lw=1)
    x = t[t.error == error]
    for group, label, colour, marker in SERIES:
        y = x[x.group.isin([group, "none"])].sort_values("share")
        ax.fill_between(100 * y.share, y.lo, y.hi, color=colour, alpha=.12, lw=0)
        ax.plot(100 * y.share, y.performance, color=colour, marker=marker, ms=6, lw=1.8, label=label, clip_on=False)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set(xlim=(-2, 102), ylim=(-20, 40), xticks=[0, 20, 40, 60, 80, 100])
    ax.grid(color="#ececea", lw=.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Part of the possible gain\nobtained, %")
fig.supxlabel("Share of voters with the behaviour, %", fontsize=10, y=0.11)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1))
for f in ("figures/why_mix.pdf", "figures/why_mix.png", "docs/why_mix.svg"):
    fig.savefig(ROOT / f, dpi=200)
