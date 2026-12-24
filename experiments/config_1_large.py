"""Configuration 1 on 200 new scenarios per case, with the coordination measures.

Desertion, exact polls, tau = 0.4; everyone at once (1 run) and a few at a time, rate 0.1, until
rest (20 seeds). The 12 readings, each with two destinations: candidates in contention (default),
and all who can qualify, safe included. Under rank the two are the same.

Fixed before running (24 Dec 2026). Read on "a few at a time", default destination unless said.
  H2 (the document). Margin and probability differ more in case D than outside it. Refuted if they
     differ as much outside. Read on the share of runs with different runoff pairs, averaged over
     the five widths, 95% bootstrap interval over scenarios.
  R1. Probability becomes a robustness check if it sends a different pair from margin in fewer than
     5% of runs in every case at every width. (Convention.)
  R2. Rank's difference from margin is mostly that rank sees nobody as safe if, at the reference
     (m = 3, delta = 3), the share of votes for the favourite under rank is closer to margin with
     safe included than to margin by default, and within 10 points of it, in every case. (Convention.)
Exploratory: hits, misses, false alarms, backfires and surplus.

    python experiments/config_1_large.py [--tolerance 0.4]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from config_0_1 import READINGS, SEEDS, WIDTHS        # sets the thread limits before numpy

import numpy as np
import pandas as pd

from runoff.coordination import GROUPS, coordination
from runoff.outcomes import outcomes
from runoff.scenarios import draw_scenarios
from runoff.simulate import settle

MODELS = [(n, w, r, d) for n, w, r in READINGS for d in ("contention", "can_qualify")
          if not (n == "rank" and d == "can_qualify")]


def job(item):
    sid, s = item
    base = outcomes(s, s.favourite)
    rows = []
    for name, width, reading, destination in MODELS:
        for schedule, rate, seeds in (("all at once", 1.0, 1), ("few at a time", 0.1, SEEDS)):
            for seed in range(seeds):
                status, rounds, votes, _ = settle(s, reading, "desertion", rate, seed, destination=destination)
                o = outcomes(s, votes, reading)
                rows.append(dict(scenario=sid, case=s.case, fragmented=s.fragmented, reading=name, width=width,
                                 destination=destination, schedule=schedule, seed=seed, status=status, rounds=rounds,
                                 flip=100 * ((o["first"], o["second"]) != (base["first"], base["second"])),
                                 gain=o["acceptable_finalist"] - base["acceptable_finalist"],
                                 **o, **coordination(s, votes)))
    return rows


def interval(x, rng, n=5000):
    x = np.asarray(x, float)
    return np.percentile(rng.choice(x, (n, len(x))).mean(axis=1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tolerance", type=float, default=0.4)
    a = ap.parse_args()
    scenarios = list(enumerate(draw_scenarios(200, seed=20261226, tolerance=a.tolerance)))
    with Pool() as pool:
        d = pd.DataFrame([r for rows in pool.imap_unordered(job, scenarios, chunksize=4) for r in rows])
    tag = f"_tau{a.tolerance}"
    (ROOT / "results/raw").mkdir(parents=True, exist_ok=True)
    d.to_pickle(ROOT / f"results/raw/config_1_large{tag}.pkl")
    print(f"runs {len(d):,}; not at rest {(d.status != 'rest').sum()}; unacceptable votes {(d.acceptable_vote < 100).sum()}")

    cols = ["favourite", "flip", "acceptable_finalist", "gain", "hhi", "moved", *GROUPS, "surplus"]
    keys = ["schedule", "destination", "reading", "width", "case"]
    within = d.groupby([*keys, "scenario"], sort=False)[cols].mean()
    table = within.groupby(level=list(range(5)), sort=False).mean()
    table["better"] = 100 * (within.gain > 1).groupby(level=list(range(5)), sort=False).mean()
    table["worse"] = 100 * (within.gain < -1).groupby(level=list(range(5)), sort=False).mean()
    table.round(3).to_csv(ROOT / f"results/config_1_large{tag}.csv")

    rng = np.random.default_rng(0)
    few = d[d.schedule == "few at a time"]
    def pick(name, width, destination="contention"):
        x = few[(few.reading == name) & (few.width == width) & (few.destination == destination)]
        return x.set_index(["case", "scenario", "seed"]).sort_index()

    print("\nMargin against probability, % of runs with a different pair [95%]")
    diffs, out = {}, []
    for w in WIDTHS:
        m, p = pick("margin", w), pick("probability", w)
        diffs[w] = (100 * ((m["first"] != p["first"]) | (m["second"] != p["second"]))).groupby(level=[0, 1]).mean()
        for c in "ABCD":
            lo, hi = interval(diffs[w][c], rng)
            out.append(dict(width=w, case=c, differ=diffs[w][c].mean(), lo=lo, hi=hi))
    r1 = pd.DataFrame(out).round(2)
    r1.to_csv(ROOT / f"results/config_1_large_margin_probability{tag}.csv", index=False)
    print(r1.assign(v=[f"{x.differ:.1f} [{x.lo:.1f}, {x.hi:.1f}]" for x in r1.itertuples()])
          .pivot(index="width", columns="case", values="v").to_string())
    print("R1 met:", bool((r1.differ < 5).all()))
    mean = pd.concat(diffs.values(), axis=1).mean(axis=1)
    inside, outside = mean["D"].to_numpy(), mean.drop("D").to_numpy()
    gap = [rng.choice(inside, len(inside)).mean() - rng.choice(outside, len(outside)).mean() for _ in range(5000)]
    print(f"H2: D {inside.mean():.2f}, rest {outside.mean():.2f}, difference 95% {np.percentile(gap, [2.5, 97.5]).round(2)}")

    f = table.xs("few at a time").favourite
    r2 = pd.DataFrame({"rank 3": f["contention", "rank", 3], "margin 3, safe included": f["can_qualify", "margin", 3],
                       "margin 3": f["contention", "margin", 3]})
    print("\nVotes for the favourite, %\n", r2.round(1).to_string())
    near, far = (r2["rank 3"] - r2["margin 3, safe included"]).abs(), (r2["rank 3"] - r2["margin 3"]).abs()
    print("R2 met:", bool(((near < far) & (near <= 10)).all()))

    show = ["flip", "acceptable_finalist", "gain", "better", "worse", "moved", *GROUPS, "surplus"]
    t = table.xs("few at a time")[show]
    for key in (("contention", "rank", 3), ("contention", "margin", 3), ("can_qualify", "margin", 3),
                ("contention", "margin", 6), ("can_qualify", "margin", 6), ("contention", "probability", 3)):
        print("\n", key, "\n", t.loc[key].round(1).to_string())


if __name__ == "__main__":
    main()
