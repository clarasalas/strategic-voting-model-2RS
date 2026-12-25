"""Timing and polls: running a scenario (§3.4, §3.6)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .decisions import decide

PERIODS = 20


@dataclass(frozen=True)
class Draws:
    """All the randomness of one seed. Every model run with the same seed shares it, so
    differences between models are not differences in luck."""
    opportunity: np.ndarray    # (periods, voters)
    commitment: np.ndarray     # (periods, voters)
    leaver: np.ndarray         # (voters,)
    respondents: np.ndarray    # (periods + 1, poll size)
    follower: np.ndarray       # (voters,), drawn last so that earlier results are unchanged

    @classmethod
    def from_seed(cls, seed, n_voters=2000, poll_size=1000, periods=PERIODS):
        rng = np.random.default_rng(seed)
        return cls(rng.random((periods, n_voters)), rng.random((periods, n_voters)),
                   rng.random(n_voters), rng.random((periods + 1, poll_size)), rng.random(n_voters))


def publish(kind, history, t, draws=None, lag=1):
    """The poll voters see in period t, from the true shares so far."""
    if kind == "exact":
        return history[t]
    if kind == "lagged":
        return history[max(t - lag, 0)]
    if kind == "noisy":
        u = draws.respondents[t]
        k = len(history[t])
        answers = np.searchsorted(np.cumsum(history[t])[:-1] / 100, u, side="right")
        return np.bincount(answers, minlength=k) * (100.0 / len(u))
    raise ValueError(f"unknown poll {kind!r}")


@dataclass(frozen=True)
class Campaign:
    votes: np.ndarray
    history: np.ndarray        # true shares s(0)..s(20)
    polls: np.ndarray          # published polls P(0)..P(20)
    outcome: np.ndarray        # shares after the final step
    uncommitted: np.ndarray    # share of voters uncommitted after each period
    returns: float             # moves back to the favourite, per 100 voters, over the campaign


def campaign(scenario, reading, rule, draws, poll="exact", rate=0.1, commit=0.5,
             commit_strategic=1.0, leaver_share=1.0, lag=1, destination="contention", final_step=True,
             follower_share=0.0):
    """`poll`: "exact", "lagged", "noisy", or a runoff.polls.Poll. 20 periods; each uncommitted voter decides with probability `rate`, then commits with
    probability `commit` (times `commit_strategic` if not voting for their favourite). Voters
    still uncommitted after the final poll decide once more, all together, unless final_step is False."""
    f = scenario.favourite
    votes = f.copy()
    free = np.ones(len(f), bool)
    leaver = draws.leaver < leaver_share
    follower = draws.follower < follower_share if follower_share else None
    history, polls, uncommitted, returns = [scenario.shares(votes)], [], [], 0.0
    if not isinstance(poll, str):
        fixed = poll.prepare(scenario)

    def step(who, t):
        nonlocal returns
        polls.append(publish(poll, history, t, draws, lag) if isinstance(poll, str)
                     else poll.publish(history, votes, t, draws, fixed))
        new = decide(rule, scenario, reading(polls[-1]), votes, leaver, destination, follower)
        returns += 100 * (who & (votes != f) & (new == f)).mean()
        votes[who] = new[who]

    periods = len(draws.opportunity)
    for t in range(periods):
        deciding = free & (draws.opportunity[t] < rate)
        step(deciding, t)
        chance = np.where(votes == f, commit, commit * commit_strategic)
        free &= ~(deciding & (draws.commitment[t] < chance))
        history.append(scenario.shares(votes))
        uncommitted.append(free.mean())
    before = votes.copy()
    step(free, periods)
    if not final_step:
        votes = before
    return Campaign(votes, np.array(history), np.array(polls), scenario.shares(votes),
                    np.array(uncommitted), returns)


def settle(scenario, reading, rule, rate=1.0, seed=0, leaver_share=1.0, max_rounds=500,
           destination="contention"):
    """Exact polls, no commitment, until nobody wants to move.

    Returns (status, rounds, votes, history); status is "rest", "cycle" (rate = 1 only) or
    "moving" (still moving after max_rounds).
    """
    rng = np.random.default_rng(seed)
    votes = scenario.favourite.copy()
    leaver = rng.random(len(votes)) < leaver_share
    history, seen = [scenario.shares(votes)], {votes.tobytes(): 0}
    for t in range(1, max_rounds + 1):
        new = decide(rule, scenario, reading(history[-1]), votes, leaver, destination)
        if np.array_equal(new, votes):
            return "rest", t - 1, votes, np.array(history)
        votes = np.where(rng.random(len(votes)) < rate, new, votes) if rate < 1 else new
        history.append(scenario.shares(votes))
        if rate >= 1:
            if votes.tobytes() in seen:
                return "cycle", t - seen[votes.tobytes()], votes, np.array(history)
            seen[votes.tobytes()] = t
    return "moving", max_rounds, votes, np.array(history)


def runoff_pair(shares):
    """The two candidates who qualify, in axis order; ties go to the lower index."""
    return tuple(sorted(np.argsort(-shares, kind="stable")[:2]))
