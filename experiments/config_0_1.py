"""Configurations 0 and 1: sincere voting, then desertion under each reading.

As in "Full protocol, configuration 1" of the document: exact polls, default destination, every
voter alike, 12 readings, the core set of 50 scenarios (10 per case plus 10 flagged E, drawn
among 200 per case), everyone at once (1 run) and a few at a time with rate 0.1 until rest
(20 seeds). Scenarios are new: not those of the first look.

H2: at matched tolerance margin and probability give nearly the same results, except in case D
(and for the leader's safety, which desertion alone does not show). Refuted if they differ as
much outside case D as inside it. Rank is expected to differ in cases A and D.

    python experiments/config_0_1.py [--tolerance 0.4]
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from runoff.outcomes import outcomes
from runoff.perception import Margin, Probability, Rank, matched_sigma
from runoff.scenarios import CASES, draw_scenarios
from runoff.simulate import settle

WIDTHS = (2, 3, 4, 6, 8)
READINGS = ([("rank", m, Rank(m)) for m in (2, 3)] + [("margin", d, Margin(d)) for d in WIDTHS]
            + [("probability", d, Probability(matched_sigma(d))) for d in WIDTHS])
SEEDS = 20


def core_set(seed, tolerance):
    pool = draw_scenarios(200, seed=seed, tolerance=tolerance)
    rng = np.random.default_rng(seed + 1)
    chosen = []
    for c in CASES:
        ids = [i for i, s in enumerate(pool) if s.case == c]
        chosen += [(c, i) for i in rng.choice(ids, 10, replace=False)]
    taken = {i for _, i in chosen}
    flagged = [i for i, s in enumerate(pool) if s.fragmented and i not in taken]
    chosen += [("E", i) for i in rng.choice(flagged, 10, replace=False)]
    return [(g, int(i), pool[i]) for g, i in chosen]


def job(item):
    group, sid, s = item
    base = dict(group=group, scenario=sid, case=s.case, fragmented=s.fragmented)
    rows = [dict(base, reading="sincere", width=0, schedule="none", seed=0, status="rest", rounds=0,
                 **outcomes(s, s.favourite))]
    for name, width, reading in READINGS:
        for schedule, rate, seeds in (("all at once", 1.0, 1), ("few at a time", 0.1, SEEDS)):
            for seed in range(seeds):
                status, rounds, votes, _ = settle(s, reading, "desertion", rate, seed)
                rows.append(dict(base, reading=name, width=width, schedule=schedule, seed=seed,
                                 status=status, rounds=rounds, **outcomes(s, votes, reading)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tolerance", type=float, default=0.4)
    a = ap.parse_args()
    with Pool() as pool:
        d = pd.DataFrame([r for rows in pool.map(job, core_set(20261225, a.tolerance), chunksize=1) for r in rows])
    tag = f"_tau{a.tolerance}"
    (ROOT / "results/raw").mkdir(parents=True, exist_ok=True)
    d.to_csv(ROOT / f"results/raw/config_0_1{tag}.csv", index=False)

    sincere = d[d.reading == "sincere"].set_index("scenario")
    r = d[d.reading != "sincere"].copy()
    s = sincere.loc[r.scenario]
    r["flip"] = 100 * ((r["first"].values != s["first"].values) | (r["second"].values != s["second"].values))
    r["d_acceptable_finalist"] = r.acceptable_finalist.values - s.acceptable_finalist.values
    r["d_hhi"] = r.hhi.values - s.hhi.values
    print(f"runs: {len(r)}; not at rest: {(r.status != 'rest').sum()}; "
          f"votes for an unacceptable candidate: {(d.acceptable_vote < 100).sum()}")
    print("sincere voting, acceptable finalist by group:",
          sincere.groupby("group").acceptable_finalist.mean().round(1).to_dict())
    cols = ["flip", "favourite", "d_acceptable_finalist", "d_hhi", "outside_top3", "sf_ratio", "can_qualify", "rounds"]
    # Mean over seeds within a scenario first, then over scenarios.
    within = r.groupby(["schedule", "group", "reading", "width", "scenario"], sort=False)[cols].mean()
    table = within.groupby(level=[0, 1, 2, 3], sort=False).mean().round(3)
    table.to_csv(ROOT / f"results/config_1_summary{tag}.csv")
    print(table.xs("few at a time").to_string())
    # better / worse: scenarios where desertion changes the share with an acceptable finalist by > 1 point
    w = within.xs("few at a time").d_acceptable_finalist
    print("\nshare of scenarios better | worse off (> 1 point)")
    print(pd.DataFrame({"better": (w > 1).groupby(level=[0, 1, 2], sort=False).mean(),
                        "worse": (w < -1).groupby(level=[0, 1, 2], sort=False).mean()}).unstack(0).round(2).to_string())

    key = ["schedule", "group", "scenario", "seed"]
    comp = []
    def against(x, y, label):
        m = x.merge(y, on=key, suffixes=("_a", "_b"))
        m["pair_differs"] = 100 * ((m.first_a != m.first_b) | (m.second_a != m.second_b))
        m["hhi_gap"] = (m.hhi_a - m.hhi_b).abs()
        m["acceptable_gap"] = (m.acceptable_finalist_a - m.acceptable_finalist_b).abs()
        m["favourite_gap"] = (m.favourite_a - m.favourite_b).abs()
        g = m.groupby(["schedule", "group", "scenario"])[["pair_differs", "hhi_gap", "acceptable_gap", "favourite_gap"]].mean()
        comp.append(g.assign(comparison=label).reset_index())
    pick = lambda n, k: r[(r.reading == n) & (r.width == k)]
    for k in WIDTHS:
        against(pick("margin", k), pick("probability", k), f"margin {k} ~ probability {k}")
        against(pick("rank", 3), pick("margin", k), f"rank 3 ~ margin {k}")
    against(pick("margin", 2), pick("margin", 8), "margin 2 ~ margin 8")
    against(pick("rank", 2), pick("rank", 3), "rank 2 ~ rank 3")
    c = pd.concat(comp)
    out = c.groupby(["schedule", "comparison", "group"], sort=False)[["pair_differs", "hhi_gap", "acceptable_gap", "favourite_gap"]].mean().round(3)
    out.to_csv(ROOT / f"results/config_1_comparisons{tag}.csv")
    for col in ("pair_differs", "hhi_gap", "favourite_gap"):
        print("\n", col, "(few at a time)\n", out.xs("few at a time")[col].unstack().to_string())
    # H2, with uncertainty over scenarios
    h = c[(c.schedule == "few at a time") & c.comparison.str.startswith("margin") & c.comparison.str.contains("prob")]
    h = h[h.group != "E"].groupby(["group", "scenario"])[["pair_differs", "hhi_gap"]].mean()
    inside, outside = h.loc["D"].to_numpy(), h.drop("D").to_numpy()
    rng = np.random.default_rng(0)
    boot = [rng.choice(inside, 10).mean(0) - rng.choice(outside, 30).mean(0) for _ in range(10000)]
    print("\nH2, all tolerances: D minus the rest [95% bootstrap]:")
    for i, n in enumerate(("pair differs, points", "HHI gap")):
        lo, hi = np.percentile([b[i] for b in boot], [2.5, 97.5])
        print(f"  {n}: D {inside[:, i].mean():.4f}, rest {outside[:, i].mean():.4f}, difference [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
