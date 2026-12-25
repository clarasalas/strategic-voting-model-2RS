"""Configuration 6: imperfect polls. Does the story survive when polls are wrong?

200 NEW scenarios per case, 10 seeds, tau = 0.4, default campaign. 17 published polls (runoff/polls.py) x desertion,
re-checking, leaving (20% of voters willing) x rank 3, margin 3, probability 3. Under rank nobody looks safe, so leaving is
re-checking and is not run. Re-checking is leaving with nobody willing: the control for what leaving adds.

Fixed before running (25 Dec 2026), at margin 3. Intervals: 95%, bootstrap over scenarios. Thresholds are conventions.
  S6. The story survives noise if, in case A, leaving raises the risk that the 2nd misses the runoff (leaving minus
      re-checking, same polls), interval above 0, at n = 500, 1000 and 2000. It is weakened if at n = 1000 it adds less
      than half of what it adds with exact polls.
  H6. Noisy polls create returns to the favourite; a lag alone does not. Re-checking, all cases. Refuted if returns are
      no more frequent with n = 1000 than with a lag of 1 or 2. Second half: a lag adds less than 1 return per 100 voters
      to exact polls.
  H7. A poll overstating the 2nd by 2 or 4 points lets leavers change the pair more often than exact polls. Leaving, all
      cases; refuted if the difference is not above 0. Case A is also read alone, for the 2nd's risk.
  H8. The temporary boost to the 3rd changes the pair (against the same run with exact polls) more often when more voters
      are uncommitted: h = 0.1 against h = 1, leaving, all cases, difference above 0.
  P.  The effect of perception is reported as conditional on good information if, with n = 1000, margin 3 and rank 3
      send different pairs (desertion) in fewer than half as many runs as with exact polls.
  F4, F5. Last mile, from the mean of the last ten polls to the result, noisy n = 1000 and lag 1, cases B to D: the 3rd in those
      polls gains, the 4th loses, HHI rises, more with r = 0.5 than with r = 1 on the same draws. No pass or fail:
      where they appear is the result.
The tilted sample is exploratory.

    python experiments/config_6.py
"""
import sys
from multiprocessing import Pool as Workers
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401

import numpy as np
import pandas as pd

from runoff.outcomes import outcomes
from runoff.perception import Margin, Probability, Rank, matched_sigma
from runoff.polls import Poll
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign

DRAWS = [Draws.from_seed(400 + s, poll_size=2000) for s in range(10)]
POLLS = {"exact": Poll(), "lag 1": Poll("lagged", lag=1), "lag 2": Poll("lagged", lag=2),
         **{f"noisy {n}": Poll("noisy", n=n) for n in (500, 1000, 2000)},
         "2nd +2": Poll("biased", b=2), "2nd +4": Poll("biased", b=4), "3rd +3, brief": Poll("boosted", b=3),
         **{f"tilted {'right' if b > 0 else 'left'} {abs(b)}{', noisy' if n else ''}": Poll("tilted", n=n, b=b)
            for n in (0, 1000) for b in (-4, -2, 2, 4)}}
READINGS = {"rank": Rank(3), "margin": Margin(3), "probability": Probability(matched_sigma(3))}
RULES = ("desertion", "rechecking", "leaving")
MAIN = [(g, r, p, {}) for g in READINGS for r in RULES for p in POLLS if not (g == "rank" and r == "leaving")]
H8 = [("margin", "leaving", p, dict(commit=h)) for h in (0.1, 0.25, 1) for p in ("exact", "3rd +3, brief")]
LATE = [("margin", r, p, dict(commit_strategic=0.5)) for r in RULES for p in ("exact", "lag 1", "noisy 1000")]


def job(item):
    sid, s = item
    start = np.argsort(-s.shares(s.favourite), kind="stable")
    base = outcomes(s, s.favourite)["acceptable_finalist"]
    rows = []
    for reading, rule, poll, change in MAIN + H8 + LATE:
        for seed, draws in enumerate(DRAWS):
            c = campaign(s, READINGS[reading], rule, draws, POLLS[poll], leaver_share=0.2, **change)
            o = outcomes(s, c.votes)
            pair = (o["first"], o["second"])
            late = c.polls[-10:].mean(axis=0)
            order = np.argsort(-late, kind="stable")
            rows.append((sid, s.case, reading, rule, poll, change.get("commit", 0.5), change.get("commit_strategic", 1), seed,
                         100 * pair[0] + pair[1], 100.0 * (start[0] not in pair), 100.0 * (start[1] not in pair),
                         100.0 * (set(pair) != set(start[:2])), o["acceptable_finalist"] - base, c.returns,
                         c.outcome[order[2]] - late[order[2]], c.outcome[order[3]] - late[order[3]],
                         10000 * (o["hhi"] - ((late / 100) ** 2).sum()), 100 * c.uncommitted[9]))
    return rows


COLUMNS = ["scenario", "case", "reading", "rule", "poll", "h", "r", "seed", "pair", "leader_out", "second_out", "flip", "gain",
           "returns", "late_3rd", "late_4th", "late_hhi", "uncommitted_10"]
rng = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v, float)
    lo, hi = np.percentile(rng.choice(v, (3000, len(v))).mean(axis=1), [2.5, 97.5])
    return f"{v.mean():.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    scenarios = list(enumerate(draw_scenarios(200, seed=20261230, tolerance=0.4)))
    with Workers() as pool:
        d = pd.DataFrame([r for x in pool.imap_unordered(job, scenarios, 2) for r in x], columns=COLUMNS)
    d.to_pickle(ROOT / "results/raw/config_6.pkl")
    print(f"runs {len(d):,}")
    main_ = d[(d.h == 0.5) & (d.r == 1)]
    t = main_.groupby(["reading", "rule", "poll", "case"], sort=False)[COLUMNS[9:]].mean().round(3)
    t.to_csv(ROOT / "results/config_6.csv")

    m = main_[main_.reading == "margin"]
    by = lambda x, col: x.groupby("scenario")[col].mean()
    get = lambda rule, poll, case=None: m[(m.rule == rule) & (m.poll == poll) & (True if case is None else m["case"] == case)]
    print("\nS6. Case A: risk for the 2nd and the leader with 20% of leavers, and what leaving adds")
    for p in POLLS:
        l, k = get("leaving", p, "A"), get("rechecking", p, "A")
        print(f"{p:22s} 2nd {by(l, 'second_out').mean():5.1f}  added {ci(by(l, 'second_out') - by(k, 'second_out')):24s}"
              f" leader {by(l, 'leader_out').mean():5.1f}  added {ci(by(l, 'leader_out') - by(k, 'leader_out')):24s}"
              f" gain {by(l, 'gain').mean():5.2f}  added {ci(by(l, 'gain') - by(k, 'gain'))}")
    print("\nH6. Returns per 100 voters\n", m.pivot_table(index="poll", columns="rule", values="returns", sort=False).round(2).to_string())
    r = {p: by(get("rechecking", p), "returns") for p in POLLS}
    for a, b in (("noisy 1000", "lag 1"), ("noisy 1000", "lag 2"), ("lag 1", "exact"), ("lag 2", "exact")):
        print(f"{a} minus {b}: {ci(r[a] - r[b])}")
    print("\nH7. Change of pair, leaving, minus exact polls")
    for p in ("2nd +2", "2nd +4"):
        print(p, "all", ci(by(get("leaving", p), "flip") - by(get("leaving", "exact"), "flip")),
              {c: ci(by(get("leaving", p, c), "flip") - by(get("leaving", "exact", c), "flip")) for c in "ABCD"})
    print("\nH8. Boost: % of runs with another pair than with exact polls")
    x = d[(d.reading == "margin") & (d.rule == "leaving") & (d.r == 1)].set_index(["scenario", "seed"]).sort_index()
    effect = {}
    for h in (0.1, 0.25, 0.5, 1):
        e, b = (x[(x.h == h) & (x.poll == p)] for p in ("exact", "3rd +3, brief"))
        effect[h] = (100.0 * (e.pair != b.pair)).groupby(level=0).mean()
        print(f"h {h}: uncommitted after 10 polls {e.uncommitted_10.mean():.0f}%, changed {ci(effect[h])}")
    print("h 0.1 minus h 1:", ci(effect[0.1] - effect[1]))
    print("\nP. % of runs where two readings send different pairs")
    y = main_.set_index(["scenario", "seed"]).sort_index()
    for rule in RULES:
        for a, b in (("rank", "margin"), ("margin", "probability")):
            if rule == "leaving" and a == "rank":
                continue
            z = {p: 100 * (y[(y.rule == rule) & (y.poll == p) & (y.reading == a)].pair
                           != y[(y.rule == rule) & (y.poll == p) & (y.reading == b)].pair).mean() for p in list(POLLS)[:6]}
            print(rule, a, b, {k: round(v, 1) for k, v in z.items()})
    print("\nF4, F5. Last mile, margin, cases B to D")
    q = d[(d.reading == "margin") & (d.h == 0.5) & (d["case"] != "A") & d.poll.isin(["exact", "lag 1", "noisy 1000"])]
    print(q.pivot_table(index=["poll", "rule"], columns="r", values=["late_3rd", "late_4th", "late_hhi"], sort=False).round(2).to_string())
    for col in ("late_3rd", "late_4th", "late_hhi"):
        for p in ("lag 1", "noisy 1000"):
            z = q[(q.poll == p) & (q.rule == "leaving")]
            print(col, p, "leaving, r 0.5 minus r 1:", ci(by(z[z.r == 0.5], col) - by(z[z.r == 1], col)))


if __name__ == "__main__":
    main()
