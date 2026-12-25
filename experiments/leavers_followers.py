"""False safety, and leavers against followers: how much does each outcome take?

800 NEW scenarios (200 per case), 10 new seeds, margin 3, tau = 0.4, default campaign, re-checking plus a share of
leavers and a share of followers (runoff/decisions.py: a follower whose favourite does not look safe votes for an acceptable
candidate who does). Polls carry sampling noise (n = 1000) unless said, and are right on average, or overstate the 2nd, or
understate the 3rd, by 2 or 4 points all campaign. Outcome: the candidate who starts 2nd misses the runoff. Close races = cases B, C, D.

Fixed before running (25 Dec 2026). Intervals: 95%, bootstrap over scenarios.
  FS. False safety is confirmed for a poll error if, in close races, 20% of leavers add more to the 2nd's risk with that error
      than with polls right on average, interval above 0. Four errors, each judged alone.
  F1. Followers attenuate the danger: with 20% of leavers in close races, 20% of followers lower the 2nd's risk, interval below 0.
      Judged for each poll.
  F2. Break-even: the smallest share of followers, among 5, 10, 20 and 30%, at which the 2nd's risk with 20% of leavers is no
      higher on average than with neither leavers nor followers, same polls. The danger is fragile if 5 or 10% is enough, a
      balance if it takes 20%, robust if it takes 30% or more. (Convention.)
  FB. Feedback matters, so that arithmetic on the starting intentions is not enough, if showing voters only the starting intentions
      (frozen polls) changes the 2nd's risk by at least 5 points in close races, 20% of leavers, for at least one of the two
      2-point errors. (Convention.)
Settings: FS for the 2-point errors again, one setting changed at a time.

    python experiments/leavers_followers.py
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

from runoff.outcomes import outcomes
from runoff.perception import Margin, Probability, matched_sigma
from runoff.polls import Poll
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign

DRAWS = [Draws.from_seed(500 + s) for s in range(10)]
ERRORS = {"right on average": ("exact", 0), "2nd +2": ("biased", 2), "2nd +4": ("biased", 4),
          "3rd -2": ("understated", 2), "3rd -4": ("understated", 4)}
SMALL = ("right on average", "2nd +2", "3rd -2")
LEAVERS, FOLLOWERS = (0, 0.1, 0.2, 0.3), (0, 0.05, 0.1, 0.2, 0.3)
REF = Margin(3)

RUNS = [("grid", e, p, q, REF, {}, dict(n=1000)) for e in ERRORS for p in LEAVERS for q in FOLLOWERS]
RUNS += [("no noise", e, p, q, REF, {}, {}) for e in ERRORS for p in (0, 0.2) for q in (0, 0.2)]
RUNS += [("frozen", e, p, q, REF, {}, dict(n=1000, frozen=True)) for e in ERRORS for p in (0, 0.2) for q in (0, 0.2)]
SETTINGS = {"margin 2": (Margin(2), {}), "margin 6": (Margin(6), {}), "probability 3": (Probability(matched_sigma(3)), {}),
            "h 0.25": (REF, dict(commit=0.25)), "h 1": (REF, dict(commit=1)), "r 0.5": (REF, dict(commit_strategic=0.5)),
            "tau 0.2": (REF, {})}
RUNS += [(name, e, p, 0, reading, change, dict(n=1000)) for name, (reading, change) in SETTINGS.items() for e in SMALL for p in (0, 0.2)]
COLUMNS = ["scenario", "case", "block", "error", "leavers", "followers", "seed", "second_out", "leader_out", "gain", "favourite"]


def job(item):
    sid, s = item
    narrow = replace(s, tolerance=0.2)
    order = np.argsort(-s.start, kind="stable")
    base = {id(x): outcomes(x, x.favourite)["acceptable_finalist"] for x in (s, narrow)}
    rows = []
    for block, error, p, q, reading, change, poll in RUNS:
        x = narrow if block == "tau 0.2" else s
        kind, b = ERRORS[error]
        for seed, draws in enumerate(DRAWS):
            c = campaign(x, reading, "leaving", draws, Poll(kind, b=b, **poll), leaver_share=p, follower_share=q, **change)
            o = outcomes(x, c.votes)
            pair = (o["first"], o["second"])
            rows.append((sid, s.case, block, error, p, q, seed, 100.0 * (order[1] not in pair), 100.0 * (order[0] not in pair),
                         o["acceptable_finalist"] - base[id(x)], o["favourite"]))
    return rows


def main():
    with Workers() as pool:
        d = pd.DataFrame([r for x in pool.imap_unordered(job, enumerate(draw_scenarios(200, seed=20261231, tolerance=0.4)), 2)
                          for r in x], columns=COLUMNS)
    d.to_pickle(ROOT / "results/raw/leavers_followers.pkl")
    print(f"runs {len(d):,}")
    keys = ["block", "error", "leavers", "followers"]
    d.groupby([*keys, "case"], sort=False)[COLUMNS[7:]].mean().round(2).to_csv(ROOT / "results/leavers_followers.csv")
    w = d.groupby([*keys, "case", "scenario"], sort=False)[COLUMNS[7:]].mean()
    rng = np.random.default_rng(0)
    CLOSE = ["B", "C", "D"]

    def get(block, error, p, q, col="second_out", cases=CLOSE):
        x = w.loc[block, error, p, q][col]
        return x[x.index.get_level_values("case").isin(cases)].droplevel("case").sort_index()

    def ci(v):
        lo, hi = np.percentile(rng.choice(v.to_numpy(), (3000, len(v))).mean(axis=1), [2.5, 97.5])
        return f"{v.mean():6.1f} [{lo:.1f}, {hi:.1f}]"

    added = lambda block, e, cases=CLOSE: get(block, e, 0.2, 0, cases=cases) - get(block, e, 0, 0, cases=cases)
    print("\nFS. Added to the 2nd's risk by 20% of leavers, and the difference from polls right on average")
    for block in ("grid", "no noise", *SETTINGS):
        for e in (ERRORS if block in ("grid", "no noise") else SMALL):
            print(f"{block:14s} {e:17s} none {get(block, e, 0, 0).mean():5.1f}  leavers {get(block, e, 0.2, 0).mean():5.1f}  added "
                  f"{ci(added(block, e))}  difference {ci(added(block, e) - added(block, SMALL[0])) if e != SMALL[0] else ''}")
    print("Case A:", {e: ci(added("grid", e, ["A"])) for e in ERRORS})
    print("\nF1. Effect of 20% of followers with 20% of leavers, close races")
    for e in ERRORS:
        print(f"{e:17s} 2nd {ci(get('grid', e, 0.2, 0.2) - get('grid', e, 0.2, 0))}  leader "
              f"{ci(get('grid', e, 0.2, 0.2, 'leader_out') - get('grid', e, 0.2, 0, 'leader_out'))}  acceptable finalist "
              f"{ci(get('grid', e, 0.2, 0.2, 'gain') - get('grid', e, 0.2, 0, 'gain'))}")
    print("\nF2. The 2nd's risk, close races (rows leavers, columns followers)")
    for e in ERRORS:
        g = pd.DataFrame({q: {p: get("grid", e, p, q).mean() for p in LEAVERS} for q in FOLLOWERS})
        enough = [q for q in FOLLOWERS[1:] if g.loc[0.2, q] <= g.loc[0, 0]]
        print(f"{e}: break-even for 20% of leavers: {enough[0] if enough else 'more than 0.3'}\n{g.round(1).to_string()}")
    print("\nF2 in case A")
    for e in ERRORS:
        print(e, {q: round(get("grid", e, 0.2, q, cases=["A"]).mean(), 1) for q in FOLLOWERS})
    print("\nFB. The 2nd's risk, 20% of leavers: with feedback minus frozen polls")
    for e in ERRORS:
        for q in (0, 0.2):
            print(f"{e:17s} followers {q}: frozen {get('frozen', e, 0.2, q).mean():5.1f}  live {get('grid', e, 0.2, q).mean():5.1f}  "
                  f"difference {ci(get('grid', e, 0.2, q) - get('frozen', e, 0.2, q))}")
    print("\nAcceptable finalist, change against sincere voting, close races")
    for e in ERRORS:
        print(e, {(p, q): round(get("grid", e, p, q, "gain").mean(), 2) for p in (0, 0.2) for q in (0, 0.2)})


if __name__ == "__main__":
    main()
