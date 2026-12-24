"""Hand-counted elections for the coordination measures."""
import numpy as np

from runoff.coordination import GROUPS, coordination, judge
from runoff.perception import Margin
from runoff.scenarios import draw_scenarios
from runoff.simulate import settle


def election(*blocs, k=4):
    """blocs: (number of voters, favourite, vote, acceptable candidates)."""
    f, y, acc = [], [], []
    for n, fav, vote, ok in blocs:
        f += [fav] * n
        y += [vote] * n
        row = [j in ok for j in range(k)]
        acc += [row] * n
    label, surplus = judge(np.array(f), np.array(y), np.array(acc))
    edges = np.cumsum([0] + [b[0] for b in blocs])
    names = []
    for a, b in zip(edges, edges[1:]):
        assert len(set(label[a:b])) == 1
        names.append(GROUPS[label[a]])
    return names, surplus


def test_hit_and_surplus():
    # Candidate 2 goes from 20 to 30 with 10 deserters of 3 and passes 1 (25).
    names, surplus = election((45, 0, 0, {0}), (25, 1, 1, {1}), (20, 2, 2, {2}), (10, 3, 2, {2, 3}))
    assert names == ["correct_rejection_met", "correct_rejection_hopeless", "correct_rejection_met", "hit"]
    assert surplus == 5                     # 30 against 25: five could have gone back


def test_false_alarm_when_the_destination_was_already_through():
    names, surplus = election((45, 0, 0, {0}), (15, 1, 1, {1}), (30, 2, 2, {2}), (10, 3, 2, {2, 3}))
    assert names[3] == "false_alarm_met"
    assert surplus == 10                    # all ten, 40 against 15


def test_false_alarm_when_the_destination_loses_anyway():
    names, _ = election((45, 0, 0, {0}), (35, 1, 1, {1}), (12, 2, 2, {2}), (8, 3, 2, {2, 3}))
    assert names[3] == "false_alarm_lost"


def test_backfire():
    # Ten supporters of 1 leave for 3, who loses; 1 falls behind 2 and misses the runoff.
    names, _ = election((40, 0, 0, {0}), (18, 1, 1, {1}), (10, 1, 3, {1, 3}), (25, 2, 2, {2}), (7, 3, 3, {3}))
    assert names[2] == "backfire"


def test_miss():
    # Supporters of 2 and 3 accept each other: together 35 beat 30, apart both lose.
    names, _ = election((35, 0, 0, {0}), (30, 1, 1, {1}), (20, 2, 2, {2, 3}), (15, 3, 3, {2, 3}))
    assert names == ["correct_rejection_met", "correct_rejection_met", "miss", "miss"]


def test_shares_add_up():
    for s in draw_scenarios(5, seed=11):
        assert coordination(s, s.favourite)["moved"] == 0
        for destination in ("contention", "can_qualify"):
            c = coordination(s, settle(s, Margin(4), "desertion", destination=destination)[2])
            assert abs(sum(c[g] for g in GROUPS) - 100) < 1e-6
            movers = c["hit"] + c["backfire"] + c["false_alarm_met"] + c["false_alarm_lost"]
            assert abs(movers - c["moved"]) < 1e-6
            assert -1e-9 <= c["surplus"] <= c["moved"] + 1e-9
