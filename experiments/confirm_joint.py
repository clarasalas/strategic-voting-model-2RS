"""Confirmation: how well do voters do together, is a mix of behaviours best, and when do their reactions help or hurt?

1200 NEW scenarios (300 per case, cases weighted equally), 10 new seeds, noisy polls (n = 1000), default campaign, tau = 0.4.
Joint performance = the part of the possible gain obtained, in %: (share of voters with an acceptable finalist minus the
same under sincere voting) / (the same for the best possible pair minus sincere), summed over scenarios (experiments/collective.py).
The best pair is an upper bound, not something voters could be expected to organise. Behaviours: re-checking, plus a
share of leavers and a share of followers; "neither" = no leavers and no followers. Five polls: right on average, 2nd
overstated or 3rd understated by 2 or 4 points.

Fixed before running (25 Dec 2026). Every claim comes from an exploratory result on other scenarios. 95% bootstrap
intervals over scenarios, within cases.
  J1. Voters coordinate, but poorly: with polls right on average, margin 3, neither, performance is above 0 and below 33%
      (interval inside). The 33% is a convention.
  J2. The simplest reading does better: rank 3 minus margin 3, same polls, neither, above 0.
  J3. Leavers alone hurt when polls are wrong: 20% of leavers minus neither, below 0, for each of the four errors.
  M.  A mix is best when polls are wrong: 20% of each does better than neither, than leavers alone and than followers alone.
      Confirmed for an error if the three differences are above 0. Overall claim only if this holds for all four errors.
  R.  Reactions hurt with good polls and help with bad ones: the 2nd's risk of missing the runoff, close races (B to D), 20% of
      leavers, live minus frozen polls, above 0 with polls right on average, below 0 for both 4-point errors.
Not judged: other mixes, settings changed one at a time, reactions read on joint performance.

    python experiments/confirm_joint.py
"""
import sys
from dataclasses import replace
from multiprocessing import Pool as Workers
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401

import numpy as np
import pandas as pd

from collective import by_pair
from leavers_followers import ERRORS
from runoff.perception import Margin, Probability, Rank, matched_sigma
from runoff.polls import Poll
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign, runoff_pair

DRAWS = [Draws.from_seed(600 + s) for s in range(10)]
REF, FOUR = Margin(3), [(0, 0), (0.2, 0), (0, 0.2), (0.2, 0.2)]
RUNS = [("live", e, p, q, REF) for e in ERRORS for p, q in FOUR + [(0.1, 0.1), (0.3, 0.3), (0.3, 0.1), (0.1, 0.3)]]
RUNS += [("frozen", e, p, q, REF) for e in ERRORS for p, q in FOUR]
RUNS += [("rank", e, 0, 0, Rank(3)) for e in ERRORS]
RUNS += [(name, e, p, q, reading) for name, reading in (("margin 2", Margin(2)), ("margin 6", Margin(6)),
         ("probability 3", Probability(matched_sigma(3))), ("tau 0.2", REF)) for e in ("2nd +2", "3rd -2") for p, q in FOUR]


def job(item):
    sid, s = item
    second = int(np.argsort(-s.start, kind="stable")[1])
    versions = {"wide": s, "narrow": replace(s, tolerance=0.2)}
    tables = {k: by_pair((sid, x)).set_index("pair") for k, x in versions.items()}
    rows = []
    for block, error, p, q, reading in RUNS:
        k = "narrow" if block == "tau 0.2" else "wide"
        kind, b = ERRORS[error]
        poll = Poll(kind, n=1000, b=b, frozen=block == "frozen")
        for draws in DRAWS:
            a, c = runoff_pair(campaign(versions[k], reading, "leaving", draws, poll, leaver_share=p, follower_share=q).outcome)
            t = tables[k].loc[100 * a + c]
            rows.append((sid, s.case, block, error, p, q, t.end - t.start, t.ceiling - t.start, t.taken, t.missed, t.lost,
                         100.0 * t.same, 100.0 * (not t.same and t.end > t.start), 100.0 * (not t.same and t.end < t.start),
                         100.0 * (second not in (a, c))))
    return rows


COLUMNS = ["scenario", "case", "block", "error", "leavers", "followers", "gain", "possible", "taken", "missed", "lost",
           "useless", "useful", "harmful", "second_out"]
KEYS = ["block", "error", "leavers", "followers"]


def main():
    with Workers() as pool:
        d = pd.DataFrame([r for x in pool.imap_unordered(job, enumerate(draw_scenarios(300, seed=20270101, tolerance=0.4)), 2)
                          for r in x], columns=COLUMNS)
    d.to_pickle(ROOT / "results/raw/confirm_joint.pkl")
    print(f"runs {len(d):,}")
    w = d.groupby([*KEYS, "case", "scenario"], sort=False)[COLUMNS[6:]].mean()
    rng = np.random.default_rng(0)
    index = [rng.integers(0, 300, (3000, 300)) + 300 * k for k in range(4)]
    boot = np.concatenate(index, axis=1)                       # scenarios redrawn within each case

    def get(key, col, close=False):
        x = w.loc[key][col].droplevel("case").sort_index().to_numpy()
        return x[300:] if close else x

    def performance(key):
        g, m = get(key, "gain"), get(key, "possible")
        return 100 * g.sum() / m.sum(), 100 * g[boot].sum(axis=1) / m[boot].sum(axis=1)

    def show(a, b=None):
        v, s = performance(a)
        if b is not None:
            u, r = performance(b)
            v, s = v - u, s - r
        lo, hi = np.percentile(s, [2.5, 97.5])
        return v, lo, hi

    text = lambda x: f"{x[0]:6.1f} [{x[1]:.1f}, {x[2]:.1f}]"
    out = []
    for key in w.index.droplevel(["case", "scenario"]).unique():
        v, lo, hi = show(key)
        out.append(dict(zip(KEYS, key)) | dict(performance=v, lo=lo, hi=hi) | w.loc[key].mean().to_dict()
                   | dict(second_out_close=get(key, "second_out", True).mean()))
    out = pd.DataFrame(out).round(2)
    out.to_csv(ROOT / "results/confirm_joint.csv", index=False)

    ok = "right on average"
    x = show(("live", ok, 0, 0))
    print("\nJ1. Performance, polls right on average, margin 3:", text(x), "met:", x[1] > 0 and x[2] < 33)
    x = show(("rank", ok, 0, 0), ("live", ok, 0, 0))
    print("J2. Rank minus margin:", text(x), "met:", x[1] > 0)
    print("J3. Leavers alone minus neither")
    for e in ERRORS:
        x = show(("live", e, 0.2, 0), ("live", e, 0, 0))
        print(f"  {e:17s}{text(x)}  {'met: ' + str(x[2] < 0) if e != ok else '(not judged)'}")
    print("M. 20% of each, minus neither / leavers alone / followers alone")
    for block in ("live", "margin 2", "margin 6", "probability 3", "tau 0.2"):
        for e in ERRORS if block == "live" else ("2nd +2", "3rd -2"):
            xs = [show((block, e, 0.2, 0.2), (block, e, *o)) for o in FOUR[:3]]
            print(f"  {block:14s}{e:17s}" + "  ".join(text(x) for x in xs), " all above 0:", all(x[1] > 0 for x in xs))
    print("R. Live minus frozen, 20% of leavers: the 2nd's risk in close races | joint performance")
    for e in ERRORS:
        v = get(("live", e, 0.2, 0), "second_out", True) - get(("frozen", e, 0.2, 0), "second_out", True)
        s = v[boot[:, 300:] - 300].mean(axis=1)
        print(f"  {e:17s}{text((v.mean(), *np.percentile(s, [2.5, 97.5])))}  |  {text(show(('live', e, 0.2, 0), ('frozen', e, 0.2, 0)))}")
    print("\nPerformance and the election as a whole")
    print(out[out.block.isin(["live", "rank"])].drop(columns=["lo", "hi", "gain", "possible"]).to_string(index=False))


if __name__ == "__main__":
    main()
