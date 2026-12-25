"""How much of what voters could gain together do they obtain? Reads results/confirm_joint.csv.

    python figures/joint_performance.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "results/confirm_joint.csv").set_index(["block", "error", "leavers", "followers"])
ERRORS = [("right on average", "Right on\naverage"), ("3rd -2", "3rd under-\nstated by 2"), ("2nd +2", "2nd over-\nstated by 2"),
          ("3rd -4", "3rd under-\nstated by 4"), ("2nd +4", "2nd over-\nstated by 4")]
SERIES = [("rank", 0, 0, "Everyone reads only the top three", "#5f6368", "D", "white"),
          ("live", 0, 0, "Margin: neither", "#2a78d6", "o", None), ("live", 0.2, 0, "Margin: 20% leavers", "#eb6834", "^", None),
          ("live", 0, 0.2, "Margin: 20% followers", "#4a3aa7", "s", None), ("live", 0.2, 0.2, "Margin: 20% of each", "#1a1a1a", "P", None)]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8.6, 4.3))
for i, (block, p, q, label, colour, marker, face) in enumerate(SERIES):
    x = [t.loc[(block, e, p, q)] for e, _ in ERRORS]
    y = [r.performance for r in x]
    ax.errorbar([k + (i - 2) * 0.14 for k in range(5)], y, yerr=[[r.performance - r.lo for r in x], [r.hi - r.performance for r in x]],
                fmt=marker, color=colour, mfc=face or colour, ms=7, lw=1.4, label=label)
ax.set_xticks(range(5), [n for _, n in ERRORS])
ax.set(ylim=(0, 45), ylabel="Part of the possible gain obtained, %")
ax.grid(axis="y", color="#ececea", lw=.6)
ax.set_axisbelow(True)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.12, 1, 1))
for f in ("figures/joint_performance.pdf", "figures/joint_performance.png", "docs/joint_performance.svg"):
    fig.savefig(ROOT / f, dpi=200)
