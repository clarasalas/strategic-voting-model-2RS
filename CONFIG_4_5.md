# Configurations 4 and 5: the campaign, and a share of leavers (25 Dec 2026)

800 scenarios (200 per case), exact polls, tau = 0.4, 10 seeds, 576,000 campaigns. Rules fixed beforehand in
`experiments/config_4_5.py`; tables in `results/config_4_5.csv` and `results/config_5_case_A.csv`.
Numbers: margin, 3 points. Probability gives the same picture.

## Against the rules

- **C4: the final step is kept.** With every voter a leaver it changes the pair in 46-54% of campaigns. Under desertion
  it does so in 0-2%, so there the campaign does reduce to "a few at a time" stopped after 20 polls.
- **H4: half right.** Case A: the leader ends 2.7, 4.9 and 6.6 points lower with 10, 20 and 30% of leavers, as expected.
  Case B: 2.2, 4.0 and 5.2 points lower than without leavers, against the expectation that deserters would refill it.
- **S not met.** With 20% of leavers in case A the leader misses the runoff in 3.4% of campaigns (95% interval 1.9 to
  5.2), under the 5% fixed beforehand.

## Exploratory

- **The 2nd is the one exposed.** Case A, 20% of leavers: the 2nd misses the runoff in 13.2% of campaigns (9.5 to 17.3),
  and in 32% when it starts 4-6 points above the 3rd; never when the gap exceeds 8 points. The rule S looked at the
  leader only. To be confirmed on new scenarios.
- **The effect is not linear.** Up to 30% of leavers the average share of voters with an acceptable finalist stays above
  sincere voting in every case; at 50% it is below in every case (-0.4 to -3.5 points).
- **The average loss comes from the final step.** With everyone a leaver, commitment alone changes little; adding the final step
  turns the average gain (+1.0 to +4.2) into a loss (-0.9 to -2.1). About a third of voters then decide at once on the same poll.
- **But it is not the only danger.** With full commitment (h = 1) or faster decisions (rate 0.5 or 1), few or no voters
  are left for the final step and the leader misses the runoff more often in case A (43-72%).

- **At realistic shares the final step matters little:** case A, 20% of leavers, the 2nd misses the runoff in 11.7% of
  campaigns without it, against 13.2% with it.

## Limits

One campaign setting varied at a time, not the full grid. "Leavers" are a share of all voters, drawn at random. H5 is cited in the
document but not stated in the text consulted, so it is not tested. Exact polls: configuration 6 relaxes this.
