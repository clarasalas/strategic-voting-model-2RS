"""How many leavers does it take? Configuration 5, case A (two clear leaders), margin at 3 points.

    python figures/share_of_leavers.py      # after experiments/config_4_5.py, which writes the raw runs
Writes figures/share_of_leavers.{pdf,png}, docs/share_of_leavers.svg and results/config_5_case_A.csv.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runoff.scenarios import draw_scenarios  # noqa: E402

LINES = [("second_out", "The 2nd misses the runoff", "#eb6834", "^"), ("leader_out", "The leader misses the runoff", "#2a78d6", "o")]


def runs():
    d = pd.read_pickle(ROOT / "results/raw/config_4_5.pkl")
    d = d[(d.config == 5) & (d.reading == "margin") & (d["case"] == "A")].copy()
    second = {i: int(np.argsort(-s.shares(s.favourite), kind="stable")[1])
              for i, s in enumerate(draw_scenarios(200, seed=20261226, tolerance=0.4)) if s.case == "A"}
    two = d.scenario.map(second)
    d["second_out"] = 100.0 * ((d["first"] != two) & (d["second"] != two))
    d["ending"], p = d.variant.str.split(", p ").str[0], d.variant.str.split(", p ").str[1]
    d["p"] = 100 * p.astype(float)
    return d


def main():
    d = runs()
    rng, rows = np.random.default_rng(0), []
    for (ending, p), x in d.groupby(["ending", "p"]):
        for col in ("second_out", "leader_out", "flip", "gain"):
            v = x.groupby("scenario")[col].mean().to_numpy()
            lo, hi = np.percentile(rng.choice(v, (4000, len(v))).mean(axis=1), [2.5, 97.5])
            rows.append(dict(ending=ending, p=p, measure=col, mean=v.mean(), lo=lo, hi=hi))
    t = pd.DataFrame(rows).round(2)
    t.to_csv(ROOT / "results/config_5_case_A.csv", index=False)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True)
    for ax, ending, title in zip(axes, ("final step", "no final step"),
                                 ("With a final rush after the last poll", "Without the final rush")):
        for col, label, colour, marker in LINES:
            x = t[(t.ending == ending) & (t.measure == col)]
            ax.fill_between(x.p, x.lo, x.hi, color=colour, alpha=.15, lw=0)
            ax.plot(x.p, x["mean"], color=colour, marker=marker, ms=5, lw=1.8, label=label)
        ax.axvspan(18, 22, color="#ececea", zorder=0, lw=0)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.set(xlabel="Voters willing to leave a safe favourite, %", xlim=(0, 100), ylim=(0, 60))
        ax.grid(color="#ececea", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("% of simulated campaigns")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for f in ("figures/share_of_leavers.pdf", "figures/share_of_leavers.png", "docs/share_of_leavers.svg"):
        fig.savefig(ROOT / f, dpi=200)
    print(t[t.ending == "final step"].pivot(index="p", columns="measure", values="mean").to_string())
    print(t[(t.p == 20)].to_string())
    x = d[(d.ending == "final step") & d.p.isin([10, 20, 30])]
    print(x.pivot_table(index=pd.cut(x.gap23, [4, 6, 8, 10, 15, 40]), columns="p", values=["second_out", "leader_out"], observed=True).round(1).to_string())


if __name__ == "__main__":
    main()
