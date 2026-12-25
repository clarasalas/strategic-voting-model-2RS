"""Electorates, starting polls, candidate line-ups and cases (§6, §14 items 76-80).

The starting poll is drawn first. It fixes each candidate's stretch of supporters on the axis,
the candidate is placed inside that stretch, and valences are solved so that sincere voting
reproduces the starting poll.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import truncnorm

CASES = ("A", "B", "C", "D")
CASE_LABELS = {"A": "two clear leaders", "B": "safe leader, race for 2nd",
               "C": "three for two", "D": "four or more in the race"}


def electorate_quantile(u, spread):
    """Quantile function of a normal(0, spread) truncated to [-1, 1]."""
    return truncnorm.ppf(u, -1 / spread, 1 / spread, scale=spread)


def voter_positions(n_voters, spread):
    """Voters sit at the quantiles, so the electorate adds no sampling noise."""
    return electorate_quantile((np.arange(n_voters) + 0.5) / n_voters, spread)


def solve_valences(positions, boundaries):
    """Valences for which neighbours j, j+1 are equally liked exactly at boundaries[j] (§6.3)."""
    gap = np.diff(positions)
    middle = (positions[:-1] + positions[1:]) / 2
    return np.concatenate([[0.0], np.cumsum(-2 * gap * (boundaries - middle))])


def classify_case(shares, gap=4.0):
    """The four cases are a partition on the gaps of the starting poll (§6.4)."""
    s = np.sort(shares)[::-1]
    if s[1] - s[2] > gap:
        return "A"
    if s[2] - s[3] <= gap:
        return "D"
    return "B" if s[0] - s[1] > gap else "C"


@dataclass
class Scenario:
    start: np.ndarray          # starting poll, in axis order, points
    positions: np.ndarray
    valences: np.ndarray
    voters: np.ndarray
    tolerance: float
    case: str
    fragmented: bool           # flag E: the larger side has no candidate in the top two
    utility: np.ndarray = field(init=False, repr=False)
    favourite: np.ndarray = field(init=False, repr=False)
    acceptable: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        distance = np.abs(self.voters[:, None] - self.positions[None, :])
        self.utility = self.valences - distance ** 2
        self.favourite = self.utility.argmax(axis=1)
        # By distance only: valence carries historical size, which would otherwise count
        # viability twice (§14 item 77). The favourite is always acceptable.
        self.acceptable = distance <= self.tolerance
        self.acceptable[np.arange(len(self.voters)), self.favourite] = True
        self._best = {}

    @property
    def n_candidates(self):
        return len(self.positions)

    def shares(self, votes):
        return np.bincount(votes, minlength=self.n_candidates) * (100.0 / len(votes))

    def best_acceptable(self, among):
        """Each voter's most preferred acceptable candidate in the mask `among`; -1 if none."""
        key = among.tobytes()
        if key not in self._best:
            allowed = self.acceptable & among
            best = np.where(allowed, self.utility, -np.inf).argmax(axis=1)
            best[~allowed.any(axis=1)] = -1
            self._best[key] = best
        return self._best[key]


def _keeps_apart(order_shares, n_apart):
    big = np.sort(np.argsort(-order_shares)[:n_apart])
    return n_apart < 2 or np.diff(big).min() > 1


def build_scenario(start, rng, voters, spread, tolerance, gap=4.0):
    """Place candidates inside their supporters' stretch and solve the valences."""
    cumulative = np.clip(np.cumsum(start) / 100, 0, 1)
    edges = np.concatenate([[-1.0], electorate_quantile(cumulative[:-1], spread), [1.0]])
    positions = rng.uniform(edges[:-1], edges[1:])
    valences = solve_valences(positions, edges[1:-1])

    supporters_median = electorate_quantile(cumulative - start / 200, spread)
    side = np.sign(np.round(supporters_median, 12))
    left, right = start[side < 0].sum(), start[side > 0].sum()
    bigger = -1 if left > right else 1
    top_two = np.argsort(-start, kind="stable")[:2]
    fragmented = bool(left != right and not (side[top_two] == bigger).any())
    return Scenario(start, positions, valences, voters, tolerance,
                    classify_case(start, gap), fragmented)


def draw_scenarios(per_case, seed, n_candidates=10, spread=0.4, tolerance=0.4, n_voters=2000,
                   n_apart=4, min_share=0.5, gap=4.0):
    """Draw starting polls until every case has `per_case` line-ups.

    Shares: flat Dirichlet, every share >= min_share. Order on the axis: random, except that
    the `n_apart` largest candidates are never neighbours.
    """
    if n_apart >= 2 and n_candidates < 2 * n_apart - 1:
        raise ValueError(f"{n_candidates} candidates cannot keep the {n_apart} largest apart")
    rng = np.random.default_rng(seed)
    voters = voter_positions(n_voters, spread)
    found = {c: [] for c in CASES}
    while any(len(v) < per_case for v in found.values()):
        start = 100 * rng.dirichlet(np.ones(n_candidates))
        if start.min() < min_share or len(found[classify_case(start, gap)]) >= per_case:
            continue
        while not _keeps_apart(start, n_apart):
            start = rng.permutation(start)
        s = build_scenario(start, rng, voters, spread, tolerance, gap)
        found[s.case].append(s)
    return [s for c in CASES for s in found[c]]
