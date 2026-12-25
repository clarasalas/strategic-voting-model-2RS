# Map of regimes: leavers against followers (25 Dec 2026)

Instead of choosing the shares of leavers and followers, every combination from 0 to 100%. `experiments/phase_map.py`: 400 new races, 1,372,800
campaigns; `experiments/border.py`: 1,600 other new races, 960,000 campaigns. Rules fixed before each run. Margin 3, polls of 1,000, tau = 0.4.
Stability = how often two campaigns of the same race that differ only by chance end with the same two finalists.

## Against the rules

- **P1, the border moves with the polls: not met at first, met on more races.** Share of leavers from which voters do worse than under sincere
  voting, without followers. First attempt (400 races): 36 against 56%, difference -19.7 [-61.7, 0.0]. Second attempt (1,600 new races),
  decided after seeing the first:

  | Polls | No followers | 20% followers |
  |---|---|---|
  | Right on average | 49% [46, 53] | 88% [81, 100] |
  | 3rd understated by 2 | 44% [39, 49] | 83% [71, 100] |
  | 2nd overstated by 4 | 33% [27, 40] | 52% [48, 57] |

  2nd overstated by 4 against polls right on average: -16.6 [-20.6, -12.2] without followers, -36.2 [-43.7, -31.5] with 20%.
- **P2 confirmed: balance is not enough.** 100% of each does 25 to 29 points worse than 40% of each.
- **P3 confirmed.** Without leavers, 50% of followers add 6.2 points [3.9, 8.9] with good polls, and 7.0 points less with the 2nd overstated by 4. There, they add
  19.2 points more [13.6, 25.3] when 30% of voters are leavers.
- **P4 refuted: no stable but bad region.** No combination is both harmful and more stable than nobody leaving or following.
- **S not met: this is not shown to be a phase transition.** The border does not get clearly sharper from 500 to 8,000 voters. Say "map of regimes".
- **E confirmed.** 30, 40 or 50% of each beats nobody leaving or following, by 6.7 to 12.1 points, for the three polls.

## Exploratory

- **Harm and unpredictability go together.** With polls right on average, two replays agree 86% of the time when nobody leaves or follows, and 34%
  with 60% of leavers alone. Across combinations, the rank correlation between stability and harmful elections is -0.84 to -0.96.
- A rule of thumb on the map: with up to 60% of leavers and at least as many followers, voters do better than with neither, for the three polls.

## Limits

Performance is close to 0 along a wide band, so the border is a region more than a line. One reading (margin 3) and one set of campaign settings. The
map does not say where real voters are on it.
