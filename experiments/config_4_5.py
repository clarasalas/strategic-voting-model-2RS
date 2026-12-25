"""Configurations 4 and 5: what in the campaign makes leaving harmful, and with how many leavers?

The 800 scenarios of config_1_large.py, exact polls, tau = 0.4, 10 seeds, margin and probability at 3 points.

Configuration 4. Desertion and leaving (every voter a leaver), one change at a time around the default
campaign (20 polls, rate 0.1, commitment h = 0.5, r = 1, final step):
  2 x 2            commitment (h = 0 or 0.5) x final step (without or with)
  sweeps           h = 0.1, 0.25, 1; rate = 0.5, 1; r = 0.5, 0.2 (leaving only)
The document plans the full h x rate grid; this is one parameter at a time.

Configuration 5. Leaving at the default campaign with a share of leavers p = 0, 0.01, 0.05, 0.1, 0.2, 0.3,
0.5, 1, with and without the final step. Draws are nested: the leavers at 0.1 are among those at 0.2.
0.2 is close to the 18-22% of supporters of the two favourites who said they intended to leave in 2002
(Blais 2004); that is an intention, among those supporters.

Fixed before running (25 Dec 2026), at margin 3:
  C4. If the final step changes the pair in fewer than 5% of default campaigns in every case, for both
      behaviours, the campaign reduces to "a few at a time" stopped after 20 polls. (Convention.)
  H4. In case A, at p = 0.1, 0.2 and 0.3, the starting leader ends more than 1 point lower than at p = 0;
      in case B, not. Refuted if the loss is below 1 point in case A.
  S.  The harm survives realistic shares if, at p = 0.2 in case A, the starting leader misses the runoff in at
      least 5% of runs. At p = 0 nothing moves in case A at this width (built in). (Convention.)
Exploratory: which of commitment and the final step does the damage; the shape of the effect in p.

    python experiments/config_4_5.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401  sets the thread limits before numpy

import numpy as np
import pandas as pd

from runoff.coordination import GIVEN_UP, GROUPS, coordination, given_up
from runoff.outcomes import outcomes
from runoff.perception import Margin, Probability, matched_sigma
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign

SEEDS = 10
DRAWS = [Draws.from_seed(s) for s in range(SEEDS)]
READINGS = [("margin", Margin(3)), ("probability", Probability(matched_sigma(3)))]
DEFAULT = dict(rate=0.1, commit=0.5, commit_strategic=1.0, leaver_share=1.0, final_step=True)
SHARES = (0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1)

VARIANTS = [(4, rule, label, change) for rule in ("desertion", "leaving") for label, change in [
    ("no commitment, no final step", dict(commit=0, final_step=False)),
    ("no commitment, final step", dict(commit=0)),
    ("commitment, no final step", dict(final_step=False)),
    ("default", {}),
    ("h 0.1", dict(commit=0.1)), ("h 0.25", dict(commit=0.25)), ("h 1", dict(commit=1)),
    ("rate 0.5", dict(rate=0.5)), ("rate 1", dict(rate=1))]]
VARIANTS += [(4, "leaving", f"r {r}", dict(commit_strategic=r)) for r in (0.5, 0.2)]
VARIANTS += [(5, "leaving", f"{'final step' if f else 'no final step'}, p {p}", dict(leaver_share=p, final_step=f))
             for f in (True, False) for p in SHARES]


def job(item):
    sid, s = item
    start = s.shares(s.favourite)
    base, leader, ranked = outcomes(s, s.favourite), int(np.argmax(start)), np.sort(start)[::-1]
    rows = []
    for name, reading in READINGS:
        for config, rule, label, change in VARIANTS:
            for seed in range(SEEDS):
                c = campaign(s, reading, rule, DRAWS[seed], **{**DEFAULT, **change})
                o = outcomes(s, c.votes)
                rows.append(dict(scenario=sid, case=s.case, gap23=ranked[1] - ranked[2], config=config, reading=name,
                                 rule=rule, variant=label, seed=seed, uncommitted=100 * c.uncommitted[-1],
                                 final_move=np.abs(c.outcome - c.history[-1]).sum() / 2,
                                 leader_change=c.outcome[leader] - start[leader],
                                 flip=100 * ((o["first"], o["second"]) != (base["first"], base["second"])),
                                 leader_out=100 * (leader not in (o["first"], o["second"])),
                                 gain=o["acceptable_finalist"] - base["acceptable_finalist"],
                                 **o, **coordination(s, c.votes), **given_up(s, c.votes)))
    return rows


def main():
    scenarios = list(enumerate(draw_scenarios(200, seed=20261226, tolerance=0.4)))
    with Pool() as pool:
        d = pd.DataFrame([r for rows in pool.imap_unordered(job, scenarios, chunksize=2) for r in rows])
    d.to_pickle(ROOT / "results/raw/config_4_5.pkl")
    print(f"runs {len(d):,}; unacceptable votes {(d.acceptable_vote < 100).sum()}")
    cols = ["uncommitted", "final_move", "leader_change", "favourite", "flip", "leader_out", "acceptable_finalist",
            "gain", "moved", *GROUPS, *GIVEN_UP]
    keys = ["config", "reading", "rule", "variant", "case"]
    within = d.groupby([*keys, "scenario"], sort=False)[cols].mean()
    table = within.groupby(level=list(range(5)), sort=False).mean()
    table["worse"] = 100 * (within.gain < -1).groupby(level=list(range(5)), sort=False).mean()
    table.round(3).to_csv(ROOT / "results/config_4_5.csv")

    for reading in ("margin", "probability"):
        x = d[(d.reading == reading) & (d.config == 4)].set_index(["case", "scenario", "seed"]).sort_index()
        print(f"\n=== {reading}\nC4. % of runs where the final step changes the pair")
        for rule in ("desertion", "leaving"):
            a = x[(x.rule == rule) & (x.variant == "default")]
            b = x[(x.rule == rule) & (x.variant == "commitment, no final step")]
            print(rule, (100 * ((a["first"] != b["first"]) | (a["second"] != b["second"]))).groupby(level=0).mean().round(1).to_dict())
        for config in (4, 5):
            for col in ("leader_out", "gain", "leader_change", "flip", "favourite_lost", "second_won", "uncommitted", "final_move"):
                t = table.loc[config, reading][col].unstack("case")
                print(f"\nconfiguration {config}, {col}\n", t.round(2).to_string())


if __name__ == "__main__":
    main()
