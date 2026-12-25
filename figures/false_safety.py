"""False safety: polls that overstate the 2nd, with and without leavers. Configuration 6, margin at 3 points.

    python figures/false_safety.py      # after experiments/config_6.py
Writes figures/false_safety.{pdf,png}, docs/false_safety.svg and results/config_6_false_safety.csv.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CASES = {"A": "Two clear leaders", "B": "Race for second", "C": "Three for two places", "D": "Four or more in the race"}
LINES = [("leaving", "20% of voters willing to leave", "#eb6834", "^"), ("rechecking", "Nobody willing to leave", "#2a78d6", "o")]

d = pd.read_pickle(ROOT / "results/raw/config_6.pkl")
d = d[(d.reading == "margin") & (d.h == 0.5) & (d.r == 1)]
rng, rows = np.random.default_rng(0), []
for case in CASES:
    for rule, *_ in LINES:
        for b, poll in ((0, "exact"), (2, "2nd +2"), (4, "2nd +4")):
            v = d[(d["case"] == case) & (d.rule == rule) & (d.poll == poll)].groupby("scenario").second_out.mean().to_numpy()
            lo, hi = np.percentile(rng.choice(v, (4000, len(v))).mean(axis=1), [2.5, 97.5])
            rows.append(dict(case=case, rule=rule, overstated=b, second_out=v.mean(), lo=lo, hi=hi))
t = pd.DataFrame(rows).round(2)
t.to_csv(ROOT / "results/config_6_false_safety.csv", index=False)

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.4), sharey=True)
for ax, (case, title) in zip(axes, CASES.items()):
    for rule, label, colour, marker in LINES:
        x = t[(t.case == case) & (t.rule == rule)]
        ax.fill_between(x.overstated, x.lo, x.hi, color=colour, alpha=.15, lw=0)
        ax.plot(x.overstated, x.second_out, color=colour, marker=marker, ms=6, lw=1.8, label=label, clip_on=False)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set(xticks=[0, 2, 4], xlim=(-.3, 4.3), ylim=(0, 100))
    ax.set_xticklabels(["exact", "+2", "+4"])
    ax.grid(color="#ececea", lw=.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("The 2nd misses the runoff,\n% of simulated campaigns")
fig.supxlabel("Points added to the 2nd in every poll", fontsize=10, y=0.12)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1))
for f in ("figures/false_safety.pdf", "figures/false_safety.png", "docs/false_safety.svg"):
    fig.savefig(ROOT / f, dpi=200)
