"""Confirmation: with a realistic share of leavers, is it the 2nd who pays when the race starts with two clear leaders?

The claim came from configuration 5 (exploratory). Here: 400 NEW case A scenarios, 10 new seeds, margin 3, exact
polls, default campaign, 20% of voters willing to leave; tau = 0.4 (main) and 0.2 (check); r = 1 (main) and 0.2.

Fixed before running (25 Dec 2026), at tau = 0.4 and r = 1:
  1. The 2nd misses the runoff more often than the leader: difference, 95% bootstrap interval over scenarios above 0.
  2. The 2nd misses it in at least 5% of campaigns (the threshold used for the leader in configuration 5).
  3. The risk is concentrated where the 3rd starts close: at least 20% of campaigns when the 2nd starts 4-6 points
     above the 3rd, under 1% when it starts more than 8 above.
The claim is robust to tolerance if 1 and 2 also hold at tau = 0.2. Thresholds are conventions.
Without leavers nobody moves in case A at this width (built in), so the whole effect comes from leaving.

    python experiments/confirm_second.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401

import numpy as np
import pandas as pd

from runoff.outcomes import outcomes
from runoff.perception import Margin
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign

DRAWS = [Draws.from_seed(200 + s) for s in range(10)]


def job(item):
    tau, sid, s = item
    start = s.shares(s.favourite)
    order = np.argsort(-start, kind="stable")
    base = outcomes(s, s.favourite)["acceptable_finalist"]
    rows = []
    for r in (1, 0.2):
        for draws in DRAWS:
            c = campaign(s, Margin(3), "leaving", draws, commit_strategic=r, leaver_share=0.2)
            o = outcomes(s, c.votes)
            pair = (o["first"], o["second"])
            rows.append(dict(tau=tau, scenario=sid, r=r, gap23=start[order[1]] - start[order[2]],
                             leader_out=100 * (order[0] not in pair), second_out=100 * (order[1] not in pair),
                             gain=o["acceptable_finalist"] - base))
    return rows


if __name__ == "__main__":
    items = [(tau, i, s) for tau in (0.4, 0.2)
             for i, s in enumerate(x for x in draw_scenarios(400, seed=20261228, tolerance=tau) if x.case == "A")]
    with Pool() as pool:
        d = pd.DataFrame([r for x in pool.imap_unordered(job, items, 4) for r in x])
    rng, rows = np.random.default_rng(0), []
    ci = lambda v: np.percentile(rng.choice(v, (4000, len(v))).mean(axis=1), [2.5, 97.5])
    for (tau, r), x in d.groupby(["tau", "r"]):
        w = x.groupby("scenario")[["leader_out", "second_out", "gain", "gap23"]].mean()
        w["difference"] = w.second_out - w.leader_out
        for m in ("leader_out", "second_out", "difference", "gain"):
            lo, hi = ci(w[m].to_numpy())
            rows.append(dict(tau=tau, r=r, measure=m, gap="all", n=len(w), mean=w[m].mean(), lo=lo, hi=hi))
        for g, y in w.groupby(pd.cut(w.gap23, [4, 6, 8, 100], labels=["4-6", "6-8", "over 8"]), observed=True):
            for m in ("leader_out", "second_out"):
                lo, hi = ci(y[m].to_numpy())
                rows.append(dict(tau=tau, r=r, measure=m, gap=g, n=len(y), mean=y[m].mean(), lo=lo, hi=hi))
    t = pd.DataFrame(rows).round(2)
    t.to_csv(ROOT / "results/confirm_second.csv", index=False)
    print(t.to_string())
