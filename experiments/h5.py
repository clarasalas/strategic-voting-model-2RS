"""H5, as recalled by the author on 25 Dec 2026 (its wording is missing from the document):
the final step changes the result more when strategic voters commit later (r < 1).

Default campaign, margin 3, exact polls, 200 NEW scenarios per case, 10 seeds, r = 1, 0.5, 0.2.
Result = the runoff pair, with against without the final step, everything before it identical.
Leaving is run with every voter a leaver and with 20%.

Fixed before this run, but after seeing on other scenarios that the final step moves more votes when r is
lower: supported for a behaviour if the pair changes more often at r = 0.2 than at r = 1, over all cases, with a
95% bootstrap interval over scenarios above 0. Refuted otherwise.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401

import numpy as np
import pandas as pd

from runoff.perception import Margin
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign, runoff_pair

DRAWS = [Draws.from_seed(100 + s) for s in range(10)]
BEHAVIOURS = [("re-checking", "rechecking", 0), ("leaving, 20%", "leaving", 0.2), ("leaving, everyone", "leaving", 1)]


def job(item):
    sid, s = item
    rows = []
    for label, rule, p in BEHAVIOURS:
        for r in (1, 0.5, 0.2):
            for draws in DRAWS:
                c = campaign(s, Margin(3), rule, draws, commit_strategic=r, leaver_share=p)
                # history[-1] is the state just before the final step: the outcome without it
                rows.append((sid, s.case, label, r, 100 * (runoff_pair(c.outcome) != runoff_pair(c.history[-1])),
                             np.abs(c.outcome - c.history[-1]).sum() / 2, 100 * c.uncommitted[-1]))
    return rows


if __name__ == "__main__":
    with Pool() as pool:
        rows = [r for x in pool.imap_unordered(job, enumerate(draw_scenarios(200, seed=20261227, tolerance=0.4)), 4) for r in x]
    d = pd.DataFrame(rows, columns=["scenario", "case", "behaviour", "r", "pair_changed", "votes_moved", "uncommitted"])
    t = d.groupby(["behaviour", "r", "case"])[["pair_changed", "votes_moved", "uncommitted"]].mean().round(2)
    t.to_csv(ROOT / "results/h5.csv")
    print(t.unstack().round(1).to_string())
    rng = np.random.default_rng(0)
    for b, x in d.groupby("behaviour"):
        w = x.groupby(["scenario", "r"]).pair_changed.mean().unstack()
        v = (w[0.2] - w[1.0]).to_numpy()
        lo, hi = np.percentile(rng.choice(v, (4000, len(v))).mean(axis=1), [2.5, 97.5])
        print(f"{b}: r=1 {w[1.0].mean():.1f}%, r=0.5 {w[0.5].mean():.1f}%, r=0.2 {w[0.2].mean():.1f}%; "
              f"difference {v.mean():.1f} [{lo:.1f}, {hi:.1f}]")
