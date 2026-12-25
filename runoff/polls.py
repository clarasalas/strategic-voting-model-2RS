"""Imperfect polls ("Information · what the poll shows", configuration 6 of the document).

A Poll turns voters' true intentions into what is published. Kinds:
  exact     the true shares.
  lagged    the true shares `lag` periods earlier.
  noisy     a fresh sample of `n` voters each period.
  biased    `b` points added, all campaign, to the candidate who starts 2nd.
  understated  `b` points removed, all campaign, from the candidate who starts 3rd.
  boosted   `b` points added, in polls 10 to 12 only, to the candidate who starts 3rd.
  tilted    voters weighted by exp(beta x), beta set so that the side right of 0 weighs `b` points too much
            (too little if b < 0). The bias follows the voters. With n > 0, sampling noise is added.
Any kind can carry sampling noise (n > 0). `frozen`: every poll describes the starting intentions, so voters
never see how others react (no feedback); errors and noise still apply.
Adding points: the others are scaled in proportion, so the poll still sums to 100.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOOST = (10, 11, 12)


def sample(shares, u):
    """Shares among respondents, from one uniform draw per respondent."""
    k = len(shares)
    answers = np.searchsorted(np.cumsum(shares)[:-1] / 100, u, side="right")
    return np.bincount(answers, minlength=k) * (100.0 / len(u))


def add_points(shares, candidate, b):
    new = shares * (100 - shares[candidate] - b) / (100 - shares[candidate])
    new[candidate] = shares[candidate] + b
    return new


def tilt(voters, b):
    """Weights exp(beta x) giving the side x > 0 `b` points more than its true share."""
    right = voters > 0
    target = right.mean() + b / 100
    excess = lambda beta: np.average(right, weights=np.exp(beta * voters)) - target
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if excess(mid) < 0 else (lo, mid)
    w = np.exp(lo * voters)
    return w / w.sum()


@dataclass(frozen=True)
class Poll:
    kind: str = "exact"
    n: int = 0
    lag: int = 0
    b: float = 0.0
    frozen: bool = False

    def prepare(self, scenario):
        """What stays fixed over a campaign: the candidate concerned, or the voters' weights."""
        if self.kind == "tilted":
            return tilt(scenario.voters, self.b)
        start = np.argsort(-scenario.shares(scenario.favourite), kind="stable")
        return {"biased": start[1], "boosted": start[2], "understated": start[2]}.get(self.kind)

    def publish(self, history, votes, t, draws, fixed):
        true = history[0 if self.frozen else t]
        if self.kind == "lagged":
            return history[max(t - self.lag, 0)]
        if self.kind == "biased" or (self.kind == "boosted" and t in BOOST):
            true = add_points(true, fixed, self.b)
        if self.kind == "understated":
            # never below 0; the candidate may have fallen since the start
            true = add_points(true, fixed, -min(self.b, true[fixed]))
        if self.kind == "tilted":
            true = 100 * np.bincount(votes, weights=fixed, minlength=len(true))
        return sample(true, draws.respondents[t, :self.n]) if self.n else true
