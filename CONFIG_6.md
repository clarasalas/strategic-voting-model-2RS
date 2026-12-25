# Configuration 6: imperfect polls (25 Dec 2026)

800 new scenarios (200 per case), 10 seeds, tau = 0.4, 20% of leavers, 1,208,000 campaigns. Rules fixed beforehand in
`experiments/config_6.py`; tables in `results/config_6.csv` and `results/config_6_false_safety.csv`. Margin, 3 points.

## Against the rules

- **S6 met: the story survives noise.** Case A, what leaving adds to the 2nd's risk of missing the runoff: 9.9 points with exact polls,
  5.7, 8.4 and 10.5 with samples of 500, 1,000 and 2,000, all intervals above 0. At 1,000 that is 85% of the exact-poll effect.
- **H6 supported.** Returns to the favourite per 100 voters (re-checking): exact 2.2, lag 2.4 and 2.6, noisy (1,000) 3.7.
- **H7 supported over all cases, but reversed in case A.** Overstating the 2nd by 2 or 4 points makes leavers change the pair 9 and
  24 points more often. In case A it is 10 and 7 points *less* often.
- **H8 supported.** The brief boost to the 3rd changes the pair in 31% of campaigns when 90% are uncommitted after ten polls (h = 0.1),
  and in 4% when 35% are (h = 1).
- **P: perception still matters with noisy polls.** Rank and margin send different pairs in 18% of runs (n = 1,000), 24% with exact
  polls. Margin against probability under leaving falls further, from 22 to 11%.
- **F4, F5: right direction, not the right explanation.** With noisy polls and leaving, the 3rd gains 0.8 and the 4th loses 0.4 points
  at the last mile, and HHI rises. Later commitment (r = 0.5) does not strengthen the first two, as the document's test
  asks. In French elections the averages are +2.6 and -2.1, poll error included.

## False safety (exploratory: the split by cause was examined after the run)

Risk that the 2nd misses the runoff, 20% of leavers against none:

| | Exact | 2nd overstated by 2 | by 4 |
|---|---|---|---|
| A. Two clear leaders | 10 / 0% | 5 / 0% | 8 / 0% |
| B. Race for second | 44 / 35% | 64 / 6% | 88 / 0% |
| C. Three for two places | 29 / 26% | 66 / 15% | 86 / 25% |
| D. Four or more in the race | 36 / 32% | 52 / 9% | 82 / 7% |

Without leavers the bias mostly protects the 2nd; with leavers it exposes it. Likely mechanism, not isolated yet: a 2nd who is
barely ahead looks safe, its supporters leave, and the polls keep hiding the fall.

## Limits

The bias is constant all campaign and known to nobody. Biases were not combined with noise for the 2nd. How large and lasting real
errors are is an empirical question. A 3-point margin is assumed. The tilted samples (exploratory) leave the case A result in place.
