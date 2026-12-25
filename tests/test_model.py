"""The code does what the protocol says, and the derived properties hold (T0)."""
import numpy as np
import pytest

from runoff.decisions import decide
from runoff.perception import Margin, Probability, Rank, View, matched_sigma, prob_top_two
from runoff.scenarios import Scenario, classify_case, draw_scenarios
from runoff.simulate import Draws, campaign, publish, runoff_pair, settle

READINGS = [Rank(2), Rank(3), Margin(2), Margin(4), Margin(8),
            Probability(matched_sigma(2)), Probability(matched_sigma(4)), Probability(matched_sigma(8))]


@pytest.fixture(scope="module")
def scenarios():
    return draw_scenarios(per_case=12, seed=7)


@pytest.fixture(scope="module")
def draws():
    return Draws.from_seed(3)


# --- scenarios ---------------------------------------------------------------------------

def test_sincere_voting_reproduces_the_starting_poll(scenarios):
    for s in scenarios:
        assert np.abs(s.shares(s.favourite) - s.start).max() <= 0.1 + 1e-9


def test_the_four_largest_are_never_neighbours(scenarios):
    for s in scenarios:
        assert np.diff(np.sort(np.argsort(-s.start)[:4])).min() > 1


@pytest.mark.parametrize("shares, case", [
    ([30, 25, 15, 10, 10, 10], "A"), ([30, 20, 18, 12, 10, 10], "B"),
    ([24, 23, 21, 12, 10, 10], "C"), ([24, 21, 19, 18, 10, 8], "D")])
def test_cases(shares, case):
    assert classify_case(np.array(shares, float)) == case


# --- readings ----------------------------------------------------------------------------

def test_prob_top_two_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for poll, sigma in [(np.array([24, 21, 19, 18, 10, 8.]), 1.7), (np.array([40, 15, 14, 13, 12, 6.]), 3.4),
                        (np.array([20, 20, 20, 20, 10, 10.]), 0.9)]:
        x = poll + sigma * rng.normal(size=(400_000, len(poll)))
        top = np.argsort(-x, axis=1)[:, :2]
        mc = np.bincount(top.ravel(), minlength=len(poll)) / len(x)
        assert np.abs(prob_top_two(poll, sigma) - mc).max() < 0.004
        assert prob_top_two(poll, sigma).sum() == pytest.approx(2, abs=1e-3)


def test_readings_invariants(scenarios):
    rng = np.random.default_rng(1)
    for poll in [s.start for s in scenarios] + list(100 * rng.dirichlet(np.ones(10), 200)):
        for r in READINGS:
            v = r(poll)
            assert v.can_qualify[np.argsort(-poll)[:2]].all()
            assert v.safe.sum() <= 2
            assert not (v.safe & ~v.can_qualify).any()


def test_margin_and_probability_agree_on_second_against_third_alone():
    # Matched widths: with the rest far away, 2nd becomes safe at the same gap (P4).
    for delta in (2, 4, 8):
        for gap, safe in ((delta * 0.97, False), (delta * 1.03, True)):
            poll = np.array([60, 20 + gap, 20, 0.0])
            assert Margin(delta)(poll).safe[1] == safe
            assert Probability(matched_sigma(delta))(poll).safe[1] == safe


def test_ties_are_treated_alike_under_rank():
    assert Rank(3)(np.array([30, 25, 15, 15, 15.])).can_qualify.all()


# --- decisions: hand-built voters --------------------------------------------------------

def _line(voters, favourites):
    """Five candidates at -.8 -.4 0 .4 .8 with tolerance .5; favourites forced."""
    s = Scenario(np.full(5, 20.0), np.array([-.8, -.4, 0, .4, .8]), np.zeros(5),
                 np.array(voters, float), 0.5, "D", False)
    assert list(s.favourite) == favourites
    return s


def _view(can, safe):
    a, b = np.zeros(5, bool), np.zeros(5, bool)
    a[can] = True
    b[safe] = True
    return View(a, b)


def test_each_branch():
    s = _line([-.8, -.4, .1, .8], [0, 1, 2, 4])
    everyone = np.ones(4, bool)
    f = s.favourite
    # 1 and 3 safe, 2 in contention. Voter 0 (fav 0, out): 1 acceptable but safe -> stays.
    v = _view([1, 2, 3], [1, 3])
    assert list(decide("desertion", s, v, f)) == [0, 1, 2, 4]
    assert list(decide("desertion", s, v, f, destination="can_qualify")) == [1, 1, 2, 3]
    # leaving: voter 1's favourite is safe -> best acceptable not safe (0 or 2, tie -> 0).
    assert list(decide("leaving", s, v, f, everyone)) == [0, 0, 2, 4]
    assert list(decide("leaving", s, v, f, ~everyone)) == [0, 1, 2, 4]
    # Everyone in contention: voters 0 and 3 desert.
    v = _view([1, 2, 3], [])
    moved = decide("desertion", s, v, f)
    assert list(moved) == [1, 1, 2, 3]
    # The destination becomes safe: a deserter stays, a re-checker goes back.
    v = _view([1, 2, 3], [1, 3])
    assert list(decide("desertion", s, v, moved)) == [1, 1, 2, 3]
    assert list(decide("rechecking", s, v, moved)) == [0, 1, 2, 4]


# --- derived properties ------------------------------------------------------------------

@pytest.mark.parametrize("rate", [1.0, 0.3])
def test_desertion_settles_and_the_top_two_never_fall(scenarios, rate):           # D1
    for s in scenarios:
        for r in READINGS:
            status, _, _, h = settle(s, r, "desertion", rate=rate)
            assert status == "rest"
            top = np.sort(h, axis=1)[:, -2:]
            assert (np.diff(top, axis=0) >= -1e-9).all()
            can = np.array([r(p).can_qualify for p in h])
            assert not (can[1:] & ~can[:-1]).any()        # nobody returns to the race


def test_rank_rules_coincide_with_exact_polls(scenarios, draws):                  # D6
    for s in scenarios:
        for m in (2, 3):
            a, b, c = (campaign(s, Rank(m), rule, draws).votes
                       for rule in ("desertion", "rechecking", "leaving"))
            assert np.array_equal(a, b) and np.array_equal(b, c)


def test_can_qualify_destination_makes_rechecking_desertion(scenarios):           # D7
    for s in scenarios:
        for r in READINGS[2:]:
            a = settle(s, r, "desertion", destination="can_qualify")
            b = settle(s, r, "rechecking", destination="can_qualify")
            assert a[0] == b[0] == "rest" and np.array_equal(a[2], b[2])


def test_nobody_deserts_with_two_clear_leaders_under_margin(scenarios, draws):    # D8
    for s in (s for s in scenarios if s.case == "A"):
        for delta in (2, 3.8):
            c = campaign(s, Margin(delta), "rechecking", draws)
            assert np.array_equal(c.votes, s.favourite)


def test_leaving_can_remove_every_rest_point(scenarios):                          # D2
    found = 0
    for s in (s for s in scenarios if s.case == "A"):
        status, rounds, _, _ = settle(s, Margin(3), "leaving")
        found += status == "cycle"
    assert found > 0


# --- campaign ----------------------------------------------------------------------------

def test_uncommitted_share(scenarios):
    s = scenarios[0]
    left = np.mean([campaign(s, Rank(3), "sincere", Draws.from_seed(i)).uncommitted[-1] for i in range(40)])
    assert left == pytest.approx((1 - 0.1 * 0.5) ** 20, abs=0.01)


def test_sincere_outcome_is_the_start_under_every_poll(scenarios, draws):
    for s in scenarios:
        for kind in ("exact", "lagged", "noisy"):
            assert np.array_equal(campaign(s, Margin(3), "sincere", draws, kind).votes, s.favourite)


def test_noisy_polls_are_unbiased_with_sampling_error():
    p = np.array([30, 25, 20, 15, 10.])
    polls = np.array([publish("noisy", [p], 0, Draws.from_seed(i, n_voters=10)) for i in range(1500)])
    assert np.abs(polls.mean(axis=0) - p).max() < 0.2
    assert np.abs(polls.std(axis=0) - np.sqrt(p * (100 - p) / 1000)).max() < 0.1


def test_lagged_poll():
    h = [np.array([1.]), np.array([2.]), np.array([3.])]
    assert publish("lagged", h, 0)[0] == 1 and publish("lagged", h, 2)[0] == 2


def test_mirrored_line_up_gives_mirrored_shares(scenarios, draws):
    for s in scenarios:
        m = Scenario(s.start[::-1], -s.positions[::-1], s.valences[::-1], s.voters, s.tolerance,
                     s.case, s.fragmented)
        flip = Draws(draws.opportunity[:, ::-1], draws.commitment[:, ::-1], draws.leaver[::-1],
                     draws.respondents, draws.follower[::-1])
        for rule in ("desertion", "rechecking", "leaving"):
            a = campaign(s, Margin(3), rule, draws).outcome
            b = campaign(m, Margin(3), rule, flip).outcome
            assert np.allclose(a, b[::-1])


def test_runoff_pair_ties():
    assert runoff_pair(np.array([10, 30, 20, 20, 20.])) == (1, 2)


def test_every_vote_is_acceptable_and_sincere_votes_are_favourites(scenarios, draws):
    from runoff.outcomes import outcomes
    for s in scenarios:
        assert outcomes(s, s.favourite)["favourite"] == 100
        for r in READINGS:
            for rule in ("desertion", "rechecking", "leaving"):
                assert outcomes(s, campaign(s, r, rule, draws, "noisy").votes)["acceptable_vote"] == 100


def test_final_step_can_be_switched_off():
    s = draw_scenarios(1, seed=3)[2]
    draws = Draws.from_seed(0)
    on = campaign(s, Margin(3), "leaving", draws)
    off = campaign(s, Margin(3), "leaving", draws, final_step=False)
    assert np.array_equal(on.history, off.history)          # same campaign, different ending
    assert np.allclose(off.outcome, off.history[-1])
    moved = on.votes != off.votes
    assert moved.mean() <= on.uncommitted[-1] + 1e-12       # only the uncommitted can move


def test_impossible_placement_is_refused():
    with pytest.raises(ValueError):
        draw_scenarios(1, seed=0, n_candidates=6)
