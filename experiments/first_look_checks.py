"""Exploratory checks after the first look (chosen after seeing its results, so not tests).

1. Matching: is margin against probability only a mismatch of widths? For each margin, the
   smallest excess over all probability widths.
2. Tolerance: do the results survive when voters accept fewer candidates?
3. Leaving with two clear leaders (case A): how often the pair is upset, by share of leavers and
   by the gap between 2nd and 3rd in the starting poll.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import first_look as fl            # sets the thread limits before numpy

import numpy as np
import pandas as pd

from first_look_tables import excess
from runoff.perception import Margin, Probability, Rank, matched_sigma
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign, runoff_pair

SEEDS = 20
SET = [("rank m=3", Rank(3))] + [(f"margin {d}", Margin(d)) for d in (2, 4, 8)] + [
    (f"probability {d}", Probability(matched_sigma(d))) for d in (2, 4, 8)]


def tolerance_job(s):
    pair, away = np.zeros((2, 2, len(SET), SEEDS), int), np.zeros((2, 2, len(SET), SEEDS))
    for p, r, v, d in np.ndindex(pair.shape):
        rule, share = (("desertion", 1.0), ("leaving", 0.2))[r]
        c = campaign(s, SET[v][1], rule, fl._draws[d], fl.POLLS[p], leaver_share=share)
        a, b = runoff_pair(c.outcome)
        pair[p, r, v, d], away[p, r, v, d] = a * 10 + b, (c.votes != s.favourite).mean()
    return pair, away


def leaving_job(s):
    out = np.zeros((2, 3, 5, SEEDS))
    base = runoff_pair(s.shares(s.favourite))
    for p, v, l, d in np.ndindex(out.shape):
        reading = (Margin(3), Probability(matched_sigma(3)), Rank(3))[v]
        c = campaign(s, reading, "leaving", fl._draws[d], fl.POLLS[p], leaver_share=(0, .05, .1, .2, .3)[l])
        out[p, v, l, d] = runoff_pair(c.outcome) != base
    return out.mean(axis=-1)


if __name__ == "__main__":
    z = np.load(ROOT / "results/raw/first_look.npz")
    names = list(z["readings"])
    print("1. excess of margin d against the closest probability width (noisy | exact), desertion")
    for p in (1, 0):
        for c in "ABCD":
            m = z["case"] == c
            row = []
            for d in fl.WIDTHS:
                e = {w: excess(z["pair"][m, p, 0, names.index(f"margin {d}")],
                               z["pair"][m, p, 0, names.index(f"probability {w}")]).mean() for w in fl.WIDTHS}
                w = min(e, key=e.get)
                row.append(f"{d}->{w}: {e[w]:.3f}")
            print(fl.POLLS[p], c, "  ".join(row))
    with Pool(os.cpu_count(), fl._init, (SEEDS,)) as pool:
        rows = []
        for tol in (0.1, 0.2, 0.3, 0.4):
            S = draw_scenarios(60, seed=5, tolerance=tol)
            P, W = (np.stack(x) for x in zip(*pool.map(tolerance_job, S, chunksize=1)))
            case = np.array([s.case for s in S])
            base = np.array([(lambda q: q[0] * 10 + q[1])(runoff_pair(s.shares(s.favourite))) for s in S])
            accept = np.mean([s.acceptable.sum(axis=1).mean() for s in S])
            for p, r in np.ndindex(2, 2):
                for c in "ABCD":
                    m = case == c
                    f = lambda v: (P[m, p, r, v] != base[m, None]).mean()
                    e = lambda a, b: excess(P[m, p, r, a], P[m, p, r, b]).mean()
                    rows.append(dict(tol=tol, accept=accept, poll=fl.POLLS[p], rule=("desertion", "leave .2")[r], case=c,
                                     away_m4=W[m, p, r, 2].mean(), flip_rank=f(0), flip_m4=f(2), flip_p4=f(5),
                                     rank_m4=e(0, 2), m4_p4=e(2, 5), m8_p8=e(3, 6), m2_m8=e(1, 3)))
        t = pd.DataFrame(rows).round(3)
        t.to_csv(ROOT / "results/first_look_tolerance.csv", index=False)
        print("\n2. tolerance\n", t.to_string(index=False))
        rows = []
        for tol in (0.2, 0.4):
            S = [s for s in draw_scenarios(250, seed=6, tolerance=tol) if s.case == "A"]
            gap = np.array([np.sort(s.start)[-2] - np.sort(s.start)[-3] for s in S])
            U = np.stack(pool.map(leaving_job, S, chunksize=1))
            for p, v in np.ndindex(2, 3):
                for lo, hi in ((4, 6), (6, 9), (9, 99)):
                    m = (gap >= lo) & (gap < hi)
                    rows.append([tol, fl.POLLS[p], ("margin 3", "probability 3", "rank m=3")[v], f"{lo}-{hi}", m.sum()]
                                + list(U[m, p, v].mean(axis=0)))
        t = pd.DataFrame(rows, columns=["tol", "poll", "reading", "gap 2nd-3rd", "n", "0", "5%", "10%", "20%", "30%"]).round(3)
        t.to_csv(ROOT / "results/first_look_leaving.csv", index=False)
        print("\n3. case A: how often the runoff pair is upset, by share of leavers\n", t.to_string(index=False))
