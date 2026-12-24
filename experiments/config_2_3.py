"""Configurations 2 and 3: re-checking, then leaving with every voter a leaver, against desertion.

The 800 scenarios of config_1_large.py (200 per case, tau = 0.4), exact polls, default destination,
margin and probability at five widths. Under rank, re-checking and leaving equal desertion (built in),
so rank runs desertion only. Three schedules:
  all at once       until rest or an exact cycle (1 run)
  few at a time     rate 0.1, until rest or 500 rounds (10 seeds)
  campaign          20 polls, h = 0.5, r = 1, final step (10 seeds). It belongs to configuration 4; the
                    protocol reads there the behaviours that do not settle.
A run that does not settle has no outcome of its own: its votes are read at the last round, as if the
election fell at an arbitrary moment, and `unstable` says how often the pair changed in the last 100 rounds.

Fixed before running (24 Dec 2026), at margin 3:
  H3. All at once, re-checking fails to settle in at least half of the B, C and D scenarios (pooled).
      Desertion always settles.
  C2. One behaviour is kept if re-checking and desertion send the same pair in at least 95% of campaign
      runs in every case. (The 95% is a convention.)
  C3a. Leavers erode a safe leader down to the safety line: few at a time, cases A and B, the starting
      leader's lead over the current 3rd, averaged over the last 100 rounds, has a median within 1.5
      points of 3. (Convention.)
  C3b. Leaving changes the pair only where the 3rd is close: in case A, on the campaign, leaving sends a
      different pair from re-checking in fewer than 5% of runs. (Convention.) The first look, which was
      exploratory, suggests this one may fail.
Exploratory: needed, wasted and missed votes; what leaving wins and costs.

    python experiments/config_2_3.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from config_0_1 import READINGS        # sets the thread limits before numpy

import numpy as np
import pandas as pd

from runoff.coordination import GIVEN_UP, GROUPS, coordination, given_up
from runoff.outcomes import outcomes
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign, settle

SEEDS, WINDOW = 10, 100
RULES = ("desertion", "rechecking", "leaving")
DRAWS = [Draws.from_seed(s) for s in range(SEEDS)]


def window(history, leader):
    """How often the pair changes, and the starting leader's lead over the current 3rd."""
    h = history[-WINDOW:]
    pair = np.sort(np.argsort(-h, axis=1, kind="stable")[:, :2], axis=1)
    change = (pair[1:] != pair[:-1]).any(axis=1).mean() if len(h) > 1 else 0.0
    return dict(unstable=100 * change, lead=(h[:, leader] - np.sort(h, axis=1)[:, -3]).mean())


def job(item):
    sid, s = item
    base = outcomes(s, s.favourite)
    start = np.sort(s.shares(s.favourite))[::-1]
    leader = int(np.argmax(s.shares(s.favourite)))
    rows = []

    def add(name, width, rule, schedule, seed, status, rounds, votes, history):
        o = outcomes(s, votes)
        rows.append(dict(scenario=sid, case=s.case, gap12=start[0] - start[1], gap23=start[1] - start[2],
                         reading=name, width=width, rule=rule, schedule=schedule, seed=seed, status=status,
                         rounds=rounds, flip=100 * ((o["first"], o["second"]) != (base["first"], base["second"])),
                         gain=o["acceptable_finalist"] - base["acceptable_finalist"],
                         leader_out=100 * (leader not in (o["first"], o["second"])),
                         **o, **coordination(s, votes), **given_up(s, votes), **window(history, leader)))

    for name, width, reading in READINGS:
        for rule in RULES[:1] if name == "rank" else RULES:
            add(name, width, rule, "all at once", 0, *settle(s, reading, rule, 1.0, 0))
            for seed in range(SEEDS):
                add(name, width, rule, "few at a time", seed, *settle(s, reading, rule, 0.1, seed))
                c = campaign(s, reading, rule, DRAWS[seed])
                add(name, width, rule, "campaign", seed, "campaign", len(c.history), c.votes, c.history)
    return rows


def main():
    scenarios = list(enumerate(draw_scenarios(200, seed=20261226, tolerance=0.4)))
    with Pool() as pool:
        d = pd.DataFrame([r for rows in pool.imap_unordered(job, scenarios, chunksize=2) for r in rows])
    d.to_pickle(ROOT / "results/raw/config_2_3.pkl")
    print(f"runs {len(d):,}; unacceptable votes {(d.acceptable_vote < 100).sum()}")
    d["settled"] = 100.0 * (d.status == "rest")
    cols = ["settled", "unstable", "lead", "favourite", "flip", "leader_out", "acceptable_finalist", "gain",
            "moved", *GROUPS, "surplus", *GIVEN_UP]
    keys = ["schedule", "rule", "reading", "width", "case"]
    within = d.groupby([*keys, "scenario"], sort=False)[cols].mean()
    table = within.groupby(level=list(range(5)), sort=False).mean()
    table["worse"] = 100 * (within.gain < -1).groupby(level=list(range(5)), sort=False).mean()
    table.round(3).to_csv(ROOT / "results/config_2_3.csv")

    ref = d[(d.reading == "margin") & (d.width == 3)]
    once = ref[ref.schedule == "all at once"].assign(no_rest=lambda x: 100.0 * (x.status != "rest"))
    print("\nH3. All at once, margin 3, % of scenarios that do not settle\n",
          once.pivot_table(index="rule", columns="case", values="no_rest").round(1).to_string())
    print("pooled B-D, re-checking:", round(once[(once.rule == "rechecking") & (once.case != "A")].no_rest.mean(), 1))

    camp = ref[ref.schedule == "campaign"].set_index(["case", "scenario", "seed"]).sort_index()
    def differ(a, b):
        a, b = camp[camp.rule == a], camp[camp.rule == b]
        return (100 * ((a["first"] != b["first"]) | (a["second"] != b["second"]))).groupby(level=0).mean().round(1).to_dict()
    print("\nC2. Campaign, different pair, re-checking against desertion:", differ("rechecking", "desertion"))
    print("C3b. Campaign, different pair, leaving against re-checking:", differ("leaving", "rechecking"))
    few = ref[(ref.schedule == "few at a time") & (ref.rule == "leaving")].groupby(["case", "scenario"]).lead.mean()
    print("C3a. Few at a time, leaving, starting leader's late lead over the 3rd, median:",
          few.groupby(level=0).median().round(2).to_dict())

    show = ["settled", "unstable", "flip", "leader_out", "acceptable_finalist", "gain", "worse", "moved", "hit",
            "backfire", "false_alarm_met", "false_alarm_lost", "miss", *GIVEN_UP]
    for schedule in ("few at a time", "campaign"):
        for rule in RULES:
            print(f"\n{schedule}, {rule}, margin 3\n", table.loc[schedule, rule, "margin", 3][show].round(1).to_string())


if __name__ == "__main__":
    main()
