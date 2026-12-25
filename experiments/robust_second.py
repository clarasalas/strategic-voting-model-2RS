"""Does "the 2nd is the one exposed" depend on the settings? One setting changed at a time.

Reference: case A, 20% of voters willing to leave, margin 3, exact polls, tau = 0.4, campaign with rate 0.1,
h = 0.5, r = 1, final step, 10 candidates, spread 0.4, the four largest never neighbours
(three with 6 candidates, where four cannot be kept apart). 200 new case A scenarios
per electoral context, 10 seeds. This does not show how settings combine: that is the sensitivity analysis.

Fixed before running (25 Dec 2026): the claim holds at a setting if the 2nd misses the runoff more often than the
leader, 95% bootstrap interval of the difference above 0. Expected from the rules: with a margin wider than the
2nd's lead over the 3rd, the 2nd does not look safe and its supporters stay, so the risk should fall at small gaps.

    python experiments/robust_second.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401

import numpy as np
import pandas as pd

from runoff.perception import Margin, Probability, matched_sigma
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign, runoff_pair

DRAWS = [Draws.from_seed(300 + s) for s in range(10)]
P = lambda d: Probability(matched_sigma(d))
BEHAVIOUR = [("reference", Margin(3), {})]
BEHAVIOUR += [(f"margin {d}", Margin(d), {}) for d in (2, 4, 6, 8)]
BEHAVIOUR += [(f"probability {d}", P(d), {}) for d in (3, 6)]
BEHAVIOUR += [(f"rate {v}", Margin(3), dict(rate=v)) for v in (0.05, 0.2, 0.5)]
BEHAVIOUR += [(f"h {v}", Margin(3), dict(commit=v)) for v in (0.1, 0.25, 1)]
CONTEXT = {"reference": {}, "6 candidates": dict(n_candidates=6, n_apart=3), "8 candidates": dict(n_candidates=8),
           "12 candidates": dict(n_candidates=12), "spread 0.3": dict(spread=0.3), "spread 0.5": dict(spread=0.5),
           "random placement": dict(n_apart=0)}


def draw(item):
    name, change = item
    return name, [s for s in draw_scenarios(200, seed=20261229, tolerance=0.4, **change) if s.case == "A"]


def job(item):
    context, sid, s = item
    start = s.shares(s.favourite)
    order = np.argsort(-start, kind="stable")
    rows = []
    for name, reading, change in BEHAVIOUR if context == "reference" else BEHAVIOUR[:1]:
        for draws in DRAWS:
            pair = runoff_pair(campaign(s, reading, "leaving", draws, leaver_share=0.2, **change).outcome)
            rows.append((name if context == "reference" else context, sid, start[order[1]] - start[order[2]],
                         100 * (order[0] not in pair), 100 * (order[1] not in pair)))
    return rows


if __name__ == "__main__":
    with Pool() as pool:
        items = [(name, i, s) for name, ss in pool.map(draw, CONTEXT.items(), 1) for i, s in enumerate(ss)]
        rows = [r for x in pool.imap_unordered(job, items, 4) for r in x]
    d = pd.DataFrame(rows, columns=["setting", "scenario", "gap23", "leader_out", "second_out"])
    rng, out = np.random.default_rng(0), []
    for name in [b[0] for b in BEHAVIOUR] + list(CONTEXT)[1:]:
        w = d[d.setting == name].groupby("scenario").mean(numeric_only=True)
        v = (w.second_out - w.leader_out).to_numpy()
        lo, hi = np.percentile(rng.choice(v, (4000, len(v))).mean(axis=1), [2.5, 97.5])
        row = dict(setting=name, n=len(w), leader_out=w.leader_out.mean(), second_out=w.second_out.mean(),
                   difference=v.mean(), lo=lo, hi=hi, holds=lo > 0)
        for a, b in ((4, 6), (6, 8), (8, 12), (12, 100)):
            y = w[(w.gap23 > a) & (w.gap23 <= b)]
            row[f"second {a}-{b}"] = y.second_out.mean()
            row[f"n {a}-{b}"] = len(y)
        out.append(row)
    t = pd.DataFrame(out).round(2)
    t.to_csv(ROOT / "results/robust_second.csv", index=False)
    print(t.to_string())
