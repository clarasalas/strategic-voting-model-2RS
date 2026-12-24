"""Was strategic voting needed? Hits, misses, false alarms, backfires and surplus.

A voter's goal is to have at least one acceptable candidate in the runoff. One vote almost never
decides anything, so votes are judged in groups, by rerunning the count with one group changed
and everyone else in place. All of this is hindsight: it uses the final votes, not what voters knew.

Movers (final vote is not the favourite). The group is all movers who ended on the same candidate;
send them back to their favourites and recount.
  hit          has an acceptable finalist now, and would not without the group's move
  backfire     has none now, and would have one without the group's move
  false alarm  the move made no difference to them: wasted
               of which `met`: they have an acceptable finalist either way (unnecessary)
                        `lost`: they have none either way (failed)

Stayers (final vote is the favourite).
  miss               has no acceptable finalist, but could have: if everyone without one who accepts
                     some candidate j had voted for j, j would have qualified
  correct rejection  the others: `met` (have an acceptable finalist) or `hopeless` (no such j)

Surplus. For each finalist, how many of its movers could go back to their favourites, in proportion,
before a non-finalist catches up.
"""
from __future__ import annotations

import numpy as np

from .simulate import runoff_pair

GROUPS = ("hit", "backfire", "false_alarm_met", "false_alarm_lost", "miss",
          "correct_rejection_met", "correct_rejection_hopeless")


def judge(favourite, votes, acceptable):
    """One label (index in GROUPS) per voter, and the surplus in number of votes."""
    n, k = acceptable.shape
    count = lambda v: np.bincount(v, minlength=k)
    has_finalist = lambda c: acceptable[:, list(runoff_pair(c))].any(axis=1)

    counts = count(votes)
    now = has_finalist(counts)
    moved = votes != favourite
    label = np.full(n, -1)

    for j in np.unique(votes[moved]):
        group = moved & (votes == j)
        without = has_finalist(count(np.where(group, favourite, votes)))
        label[group & now & ~without] = 0
        label[group & ~now & without] = 1
        label[group & now & without] = 2
        label[group & ~now & ~without] = 3

    could = np.zeros(n, bool)
    for j in range(k):
        group = ~now & acceptable[:, j]
        if group.any() and j in runoff_pair(count(np.where(group, j, votes))):
            could |= group
    label[~moved & ~now & could] = 4
    label[~moved & now] = 5
    label[~moved & ~now & ~could] = 6

    pair, surplus = runoff_pair(counts), 0.0
    for j in pair:
        group = moved & (votes == j)
        size = group.sum()
        if size:
            back = count(favourite[group]) / size          # where each returned vote goes
            rivals = [r for r in range(k) if r not in pair]
            surplus += min(size, min((counts[j] - counts[r]) / (1 + back[r]) for r in rivals))
    return label, surplus


def coordination(scenario, votes):
    """Shares of all voters, in points."""
    label, surplus = judge(scenario.favourite, votes, scenario.acceptable)
    share = np.bincount(label, minlength=len(GROUPS)) * (100 / len(votes))
    out = dict(zip(GROUPS, share))
    out["moved"] = 100 * (votes != scenario.favourite).mean()
    out["surplus"] = 100 * surplus / len(votes)
    return out


GIVEN_UP = ("second_won", "favourite_lost", "no_difference")


def given_up(scenario, votes):
    """Voters who moved away from a favourite who would have qualified with them, in points.

    `judge` cannot credit leaving: a leaver's favourite is expected to qualify anyway, and the aim is
    a second acceptable finalist. So here the group is everyone who left the same favourite f. Send
    them all back to f; if f then qualifies, they gave up a finalist, and the move
      second_won      kept f in the runoff and raised the number of finalists they accept
      favourite_lost  cost f its place
      no_difference   the rest
    It also counts deserters who left a favourite who would have made it had they all stayed.
    """
    f, acceptable, k = scenario.favourite, scenario.acceptable, scenario.n_candidates
    pair_of = lambda v: list(runoff_pair(np.bincount(v, minlength=k)))
    now = pair_of(votes)
    moved, total = votes != f, np.zeros(3)
    for j in np.unique(f[moved]):
        group = moved & (f == j)
        back = pair_of(np.where(group, j, votes))
        if j not in back:
            continue
        if j not in now:
            total[1] += group.sum()
            continue
        more = acceptable[group][:, now].sum(axis=1) > acceptable[group][:, back].sum(axis=1)
        total += [more.sum(), 0, (~more).sum()]
    return dict(zip(GIVEN_UP, total * (100 / len(votes))))
