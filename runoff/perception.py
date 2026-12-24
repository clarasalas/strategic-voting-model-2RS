"""Three ways of reading the same poll (§3.3).

A reading turns a poll into two masks: `can_qualify` and `safe`. Candidates who can qualify
but are not safe are in contention. The top two can always qualify, under every reading.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

TOL = 1e-9     # shares are multiples of 100/N: keep rounding from deciding a tie
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(48)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


@dataclass(frozen=True)
class View:
    can_qualify: np.ndarray
    safe: np.ndarray

    @property
    def contention(self):
        return self.can_qualify & ~self.safe


@dataclass(frozen=True)
class Rank:
    """Only the order counts: the top m can qualify, and nobody ever looks safe."""
    m: int = 3
    name = "rank"

    @property
    def width(self):
        return self.m

    def __call__(self, poll):
        cut = np.sort(poll)[-self.m]
        return View(poll >= cut - TOL, np.zeros(len(poll), bool))


@dataclass(frozen=True)
class Margin:
    """Gaps count: within delta points of 2nd can qualify; more than delta above 3rd is safe."""
    delta: float = 3.0
    name = "margin"

    @property
    def width(self):
        return self.delta

    def __call__(self, poll):
        third, second = np.sort(poll)[-3:-1]
        return View(poll >= second - self.delta - TOL, poll - third > self.delta + TOL)


def prob_top_two(poll, sigma):
    """P(each candidate finishes in the top two) if true shares are poll + independent N(0, sigma^2)."""
    k = len(poll)
    x = poll[:, None] + sigma * _NODES                                  # (candidate, node)
    below = ndtr((x[:, :, None] - poll) / sigma)                        # P(rival < x)
    below[np.arange(k), :, np.arange(k)] = 1.0                          # not one's own rival
    below = np.maximum(below, 1e-200)
    at_most_one_above = below.prod(axis=2) * (1 + ((1 - below) / below).sum(axis=2))
    return at_most_one_above @ _WEIGHTS


@dataclass(frozen=True)
class Probability:
    """Chances count: P(top two) >= eps can qualify; > 1 - eps is safe."""
    sigma: float = 1.29
    eps: float = 0.05
    name = "probability"

    @property
    def width(self):
        return self.sigma

    def __call__(self, poll):
        q = prob_top_two(poll, self.sigma)
        second = np.sort(poll)[-2]
        return View((poll >= second - TOL) | (q >= self.eps), q > 1 - self.eps)


def matched_sigma(delta, eps=0.05):
    """The sigma at which 2nd against 3rd, alone, is safe at the same gap as margin (P4)."""
    from scipy.stats import norm
    return delta / (norm.ppf(1 - eps) * np.sqrt(2))
