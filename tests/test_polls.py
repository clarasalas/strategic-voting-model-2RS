import numpy as np

from runoff.perception import Margin
from runoff.polls import Poll, add_points, tilt
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign

S = draw_scenarios(3, seed=21)


def test_same_as_the_string_polls():
    d = Draws.from_seed(4)
    for new, old in ((Poll(), "exact"), (Poll("lagged", lag=1), "lagged"), (Poll("noisy", n=1000), "noisy")):
        for s in S[:6]:
            assert np.array_equal(campaign(s, Margin(3), "leaving", d, new).votes,
                                  campaign(s, Margin(3), "leaving", d, old).votes)


def test_added_points():
    p = add_points(np.array([40.0, 30.0, 20.0, 10.0]), 1, 4)
    assert np.isclose(p.sum(), 100) and p[1] == 34 and np.isclose(p[0] / p[2], 2)


def test_bias_targets_the_starting_2nd_and_boost_the_3rd():
    for s in S:
        start = np.argsort(-s.start, kind="stable")
        for poll, who in ((Poll("biased", b=2), start[1]), (Poll("boosted", b=3), start[2])):
            c = campaign(s, Margin(3), "sincere", Draws.from_seed(0), poll)
            gap = c.polls[:, who] - c.history[0, who]
            on = np.ones(21, bool) if poll.kind == "biased" else np.isin(np.arange(21), (10, 11, 12))
            assert np.allclose(gap[on], poll.b) and np.allclose(gap[~on], 0)
            assert np.allclose(c.polls.sum(axis=1), 100)


def test_tilt_moves_one_side_and_noise_adds_no_bias():
    for s in S:
        for b in (-4, 2):
            w = tilt(s.voters, b)
            assert np.isclose(100 * (w[s.voters > 0].sum() - (s.voters > 0).mean()), b, atol=1e-6)
    s = S[0]
    exact = campaign(s, Margin(3), "sincere", Draws.from_seed(0), Poll("tilted", b=4)).polls[0]
    noisy = np.mean([campaign(s, Margin(3), "sincere", Draws.from_seed(i), Poll("tilted", n=1000, b=4)).polls.mean(axis=0)
                     for i in range(60)], axis=0)
    assert np.abs(exact - noisy).max() < 0.25


def test_sample_sizes():
    d = Draws.from_seed(1, poll_size=2000)
    for n in (500, 1000, 2000):
        p = campaign(S[0], Margin(3), "sincere", d, Poll("noisy", n=n)).polls * n / 100
        assert np.allclose(p, np.round(p)) and np.allclose(p.sum(axis=1), n)


def test_returns():
    d = Draws.from_seed(2)
    assert all(campaign(s, Margin(3), "sincere", d, Poll("noisy", n=500)).returns == 0 for s in S)
    assert sum(campaign(s, Margin(3), "rechecking", d, Poll("noisy", n=500)).returns for s in S) > 0
