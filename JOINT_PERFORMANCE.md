# How well do voters do together? (25 Dec 2026)

1,200 new scenarios (300 per case, equal weights), 1,164,000 campaigns, noisy polls (n = 1,000), tau = 0.4. Rules fixed beforehand in
`experiments/confirm_joint.py`; table in `results/confirm_joint.csv`. Joint performance = the part of the possible gain obtained: 0 = no
better than sincere voting, 100 = the best possible pair (an upper bound), below 0 = worse than sincere voting.

| 95% intervals in the figure | Neither | 20% leavers | 20% followers | 20% of each | Rank, top 3 |
|---|---|---|---|---|---|
| Right on average | 24.2 | 22.6 | 27.7 | 29.4 | 32.7 |
| 3rd understated by 2 | 20.3 | 19.9 | 21.2 | 27.4 | 32.3 |
| 2nd overstated by 2 | 20.5 | 18.7 | 22.0 | 26.4 | 32.5 |
| 3rd understated by 4 | 12.7 | 11.6 | 11.6 | 22.0 | 31.7 |
| 2nd overstated by 4 | 13.2 | 7.2 | 14.1 | 22.3 | 32.5 |

## Against the rules

- **J1 confirmed.** With polls right on average voters obtain 24% [21, 27] of the possible gain.
- **J2 confirmed.** Rank does 8.5 points [6.6, 10.4] better than margin.
- **J3 not confirmed as a general claim.** Leavers alone lower performance clearly for one error of four (2nd overstated by 4: -6.0 [-9.4, -2.7]).
- **M confirmed for the four errors.** 20% of each does better than neither, leavers alone and followers alone: twelve differences of 4.4 to 15.1
  points, all intervals above 0. It also holds with polls right on average, and in the eight checks with other settings.
- **R confirmed.** Reactions raise the 2nd's risk with polls right on average (+8.7 [7.3, 10.3]) and lower it with 4-point errors (-8.4 and -11.0).

## Exploratory

- **For voters as a whole, reactions help with all five polls** (+2.3 to +7.5 points of performance, every interval above 0). R is about the 2nd
  candidate's fate, not about voters' interest.
- Under rank, performance hardly depends on the poll error (31.7 to 32.7), and it stays above the 20/20 mix. But it harms more often: 15-16% of
  elections end with fewer voters served than under sincere voting, against 5-13% with the mix.

## Limits

Averages over simulated races in equal numbers per case, not over real elections. Every served voter counts the same. Why the mix does better is not
isolated: it may be complementarity or simply more voters moving to useful places.
