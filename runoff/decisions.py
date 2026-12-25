"""What a voter does with the reading, when they get to decide (§4.1).

Every rule takes the current votes and returns what each voter would vote for now.
"""
from __future__ import annotations

import numpy as np

RULES = ("sincere", "desertion", "rechecking", "leaving")


def _or_favourite(target, favourite):
    return np.where(target >= 0, target, favourite)


def decide(rule, scenario, view, votes, leaver=None, destination="contention", follower=None):
    """
    sincere     vote for the favourite.
    desertion   keep a vote that can still qualify; otherwise go to the best acceptable
                candidate in contention, or back to the favourite if there is none.
    rechecking  same, but recomputed from the favourite each time: a deserter leaves a
                destination that has become safe.
    leaving     rechecking, plus: a leaver whose favourite looks safe votes for the best
                acceptable candidate who does not look safe.
    Followers (a share of voters, on top of any rule but sincere): if the favourite does not look safe and
    another acceptable candidate does, vote for the safe one (the best, if two). The mirror of leaving.
    """
    new = _decide(rule, scenario, view, votes, leaver, destination)
    if follower is None or rule == "sincere":
        return new
    safe = scenario.best_acceptable(view.safe)
    return np.where(follower & ~view.safe[scenario.favourite] & (safe >= 0), safe, new)


def _decide(rule, scenario, view, votes, leaver, destination):
    f = scenario.favourite
    if rule == "sincere":
        return f
    targets = view.contention if destination == "contention" else view.can_qualify
    deserted = _or_favourite(scenario.best_acceptable(targets), f)
    if rule == "desertion":
        return np.where(view.can_qualify[votes], votes, deserted)
    new = np.where(view.can_qualify[f], f, deserted)
    if rule == "rechecking":
        return new
    if rule == "leaving":
        gone = _or_favourite(scenario.best_acceptable(~view.safe), f)
        return np.where(leaver & view.safe[f], gone, new)
    raise ValueError(f"unknown rule {rule!r}")
