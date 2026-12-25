"""Does a reading change how well voters detect that their move is needed, or only how easily they move?

Configuration 1 (desertion, few at a time). Hit rate = hits / (hits + misses). False-alarm rate =
false alarms / (false alarms + correct rejections). Hits and misses are judged by two different
"what if" (see runoff/coordination.py), so the rates are descriptive, not a fitted detection model.

    python figures/signal_detection.py      # writes figures/signal_detection.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CASES = {"A": "A. Two clear leaders", "B": "B. Race for second", "C": "C. Three for two places", "D": "D. Four or more in the race"}
STYLE = [("rank", "contention", "Rank (top 2, top 3)", "#4a3aa7", "s", "-"),
         ("margin", "contention", "Margin", "#2a78d6", "o", "-"),
         ("probability", "contention", "Probability", "#eb6834", "^", "-"),
         ("margin", "can_qualify", "Margin, safe candidates too", "#2a78d6", "o", ":")]

OFFSET = {("rank", 2): (7, 3), ("rank", 3): (-28, -3), ("margin", 6): (-22, 12), ("margin", 8): (2, -13)}


def rates():
    t = pd.read_csv(ROOT / "results/config_1_large_tau0.4.csv")
    t = t[t.schedule == "few at a time"].copy()
    fa = t.false_alarm_met + t.false_alarm_lost
    t["hit_rate"] = 100 * t.hit / (t.hit + t.miss)
    t["fa_rate"] = 100 * fa / (fa + t.correct_rejection_met + t.correct_rejection_hopeless)
    return t


def main():
    t = rates()
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.5), sharex=True, sharey=True)
    for ax, (case, title) in zip(axes, CASES.items()):
        ax.plot([0, 100], [0, 100], color="#cfcfca", lw=1, zorder=0)
        for reading, destination, label, colour, marker, line in STYLE:
            x = t[(t.case == case) & (t.reading == reading) & (t.destination == destination)].sort_values("width")
            hollow = destination == "can_qualify"
            ax.plot(x.fa_rate, x.hit_rate, line, color=colour, marker=marker, ms=5.5, lw=1.4, label=label,
                    mfc="white" if hollow else colour, clip_on=False)
            if case == "B" and (reading, destination) in (("margin", "contention"), ("rank", "contention")):
                for r in x.itertuples():
                    ax.annotate(f"top {r.width}" if reading == "rank" else f"{r.width} pts", (r.fa_rate, r.hit_rate),
                                xytext=OFFSET.get((reading, r.width), (7, -9)), textcoords="offset points",
                                fontsize=7.5, color="#5f6368")
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
        ax.set(xlim=(0, 50), ylim=(0, 100))
        ax.grid(color="#ececea", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Hit rate, %\n(moved, among those needed)")
    fig.supxlabel("False-alarm rate, % (moved, among those not needed)", fontsize=9, y=0.11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"figures/signal_detection.{ext}", dpi=200)
    print(t.set_index(["reading", "destination", "width", "case"])[["hit_rate", "fa_rate"]].unstack().round(0).to_string())


if __name__ == "__main__":
    main()
