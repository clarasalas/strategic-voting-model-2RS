"""Does the border move with the polls? The same question as P1 of phase_map.py, on more races.

In phase_map.py, P1 was NOT met: 36% of leavers instead of 56%, difference -19.7 [-61.7, 0.0] on 400 races. This run is a
second attempt with more precision, decided after seeing that result; both are to be reported. 1600 NEW scenarios (400 per case),
8 new seeds, everything else as in phase_map.py.

Fixed before running (25 Dec 2026):
  P1'. Without followers, the border (first share of leavers with performance 0) is lower with the 2nd overstated by 4 than with polls right on
       average: the 95% interval of the difference is below 0.
  P1b. The same with 20% of followers (seen on the map: about 51 against 88).
  E.   As many followers as leavers, 30, 40 or 50% of each, does better than nobody leaving or following: above 0 for the three polls
       (seen on the map, 20% already confirmed in confirm_joint.py).
Reported only: the border with the 3rd understated by 2.

    python experiments/border.py
"""
import sys
from multiprocessing import Pool as Workers
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401

import numpy as np
import pandas as pd

from collective import by_pair
from leavers_followers import ERRORS
from phase_map import POLLS, SHARES, border
from runoff.perception import Margin
from runoff.polls import Poll
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign, runoff_pair

PER_CASE = 400
DRAWS = [Draws.from_seed(s) for s in range(900, 908)]
CELLS = [(p, q) for q in (0, 0.2) for p in SHARES] + [(p, p) for p in (0.3, 0.4, 0.5)]


def job(item):
    sid, s = item
    t, rows = by_pair(item).set_index("pair"), []
    for error in POLLS:
        kind, b = ERRORS[error]
        for p, q in CELLS:
            pairs = []
            for draws in DRAWS:
                a, c = runoff_pair(campaign(s, Margin(3), "leaving", draws, Poll(kind, n=1000, b=b), leaver_share=p, follower_share=q).outcome)
                pairs.append(100 * a + c)
            x = t.loc[pairs]
            rows.append((sid, error, p, q, (x.end - x.start).mean(), (x.ceiling - x.start).mean()))
    return rows


def main():
    with Workers() as pool:
        d = pd.DataFrame([r for x in pool.imap_unordered(job, enumerate(draw_scenarios(PER_CASE, seed=20270104, tolerance=0.4)), 2) for r in x],
                         columns=["scenario", "error", "leavers", "followers", "gain", "possible"])
    print(f"campaigns {len(d) * len(DRAWS):,}")
    rng = np.random.default_rng(0)
    boot = np.concatenate([rng.integers(0, PER_CASE, (3000, PER_CASE)) + PER_CASE * k for k in range(4)], axis=1)
    boot = np.vstack([np.arange(4 * PER_CASE), boot])
    P = {}
    for k, x in d.sort_values("scenario").groupby(["error", "leavers", "followers"]):
        P[k] = 100 * x.gain.to_numpy()[boot].sum(axis=1) / x.possible.to_numpy()[boot].sum(axis=1)
    ci = lambda v: f"{v[0]:6.1f} [{np.percentile(v[1:], 2.5):.1f}, {np.percentile(v[1:], 97.5):.1f}]"
    for q in (0, 0.2):
        print(f"Border with {100 * q:.0f}% of followers")
        B = {e: border(np.array([P[e, p, q] for p in SHARES]).T) for e in POLLS}
        for e in POLLS:
            print(f"  {e:17s}{ci(B[e])}   minus right on average {ci(B[e] - B[POLLS[0]])}")
            print("     performance", " ".join(f"{P[e, p, q][0]:.0f}" for p in SHARES))
    print("E. As many followers as leavers, minus nobody")
    for e in POLLS:
        print(f"  {e:17s}" + "  ".join(f"{100 * p:.0f}%: {ci(P[e, p, p] - P[e, 0, 0])}" for p in (0.3, 0.4, 0.5)))
    pd.DataFrame([dict(zip(["error", "leavers", "followers"], k)) | dict(performance=v[0], lo=np.percentile(v[1:], 2.5),
                  hi=np.percentile(v[1:], 97.5)) for k, v in P.items()]).round(2).to_csv(ROOT / "results/border.csv", index=False)


if __name__ == "__main__":
    main()
