"""Coordination judged for voters together, not vote by vote. Exploratory: reads the raw runs of config_6.py.

Served = has at least one acceptable candidate in the runoff. For each scenario, from the starting intentions:
  start      share served if everyone votes for their favourite
  ceiling    share served by the best possible pair. An upper bound: nobody may be able to organise it
  chance     voters not served at the start who could be: if all the unserved who accept some candidate j voted for j,
             j would qualify, everyone else voting for their favourite
Then, for each campaign:
  taken      had a chance at the start, served at the end (joint hit)
  missed     had a chance, not served (joint miss)
  lost       served at the start, not at the end (joint backfire)
  windfall   no chance of their own, but served at the end
  performance = (served at the end - start) / (ceiling - start), over all scenarios: the part of the possible gain obtained
And the election as a whole: same pair as sincere voting (useless), or another pair serving more (useful) or fewer (harmful).

    python experiments/collective.py
"""
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401

import numpy as np
import pandas as pd

from runoff.scenarios import draw_scenarios
from runoff.simulate import runoff_pair


def by_pair(item):
    """Every possible runoff pair of a scenario, judged against the start."""
    sid, s = item
    f, acc, k = s.favourite, s.acceptable, s.n_candidates
    sincere = runoff_pair(s.shares(f))
    start = acc[:, list(sincere)].any(axis=1)
    chance = np.zeros(len(f), bool)
    for j in range(k):
        group = ~start & acc[:, j]
        if group.any() and j in runoff_pair(s.shares(np.where(group, j, f))):
            chance |= group
    rows = []
    for a, b in combinations(range(k), 2):
        end = acc[:, a] | acc[:, b]
        rows.append((sid, 100 * a + b, (a, b) == sincere, *(100 * x.mean() for x in (
            start, end, chance, chance & end, chance & ~end, start & ~end, ~start & ~chance & end))))
    t = pd.DataFrame(rows, columns=["scenario", "pair", "same", "start", "end", "chance", "taken", "missed", "lost", "windfall"])
    t["ceiling"] = t.end.max()
    return t


def judge(d, seed):
    """Adds the joint outcome to runs that carry `scenario` and `pair`."""
    with Pool() as pool:
        pairs = pd.concat(pool.map(by_pair, enumerate(draw_scenarios(200, seed=seed, tolerance=0.4)), 8))
    d = d.merge(pairs, on=["scenario", "pair"], how="left", validate="many_to_one")
    d["useless"], d["useful"] = 100.0 * d.same, 100.0 * (~d.same & (d.end > d.start))
    d["harmful"] = 100.0 * (~d.same & (d.end < d.start))
    return d


def summary(d, keys):
    t = d.groupby(keys, sort=False)[["start", "end", "ceiling", "chance", "taken", "missed", "lost", "windfall",
                                      "useless", "useful", "harmful"]].mean()
    t["performance"] = 100 * (t.end - t.start) / (t.ceiling - t.start)
    return t


if __name__ == "__main__":
    d = pd.read_pickle(ROOT / "results/raw/config_6.pkl")
    d = judge(d[(d.h == 0.5) & (d.r == 1)], 20261230)
    d["ok"] = np.isclose(d.end - d.start, d.gain)
    print("matches the recorded gains:", bool(d.ok.all()))
    t = summary(d, ["poll", "reading", "rule", "case"])
    t.round(2).to_csv(ROOT / "results/collective_config_6.csv")
    a = summary(d, ["poll", "reading", "rule"])
    for poll in ("exact", "noisy 1000", "2nd +4"):
        print("\n", poll, "\n", a.loc[poll].round(1).to_string())
    print("\nexact, margin, by case\n", t.loc["exact", "margin"].round(1).to_string())
