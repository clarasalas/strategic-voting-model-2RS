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

- **H5 supported** (`experiments/h5.py`, 800 new scenarios; wording as recalled by the author, missing from the document):
  the final step changes the result more when strategic voters commit later. Campaigns where it changes the pair,
  r = 1 against r = 0.2: re-checking 4 and 18%; leaving, 20% of leavers, 14 and 40%; everyone a leaver, 48 and 58%.
  All three differences have 95% intervals above 0. With 20% of leavers the rise is in cases B-D, not in A (7% at both).
  Part of it is expected from the rules: a lower r leaves more voters uncommitted (35% to 40-46% with 20% of leavers).

## Exploratory

- **The 2nd is the one exposed.** Case A, 20% of leavers: the 2nd misses the runoff in 13.2% of campaigns (9.5 to 17.3),
  and in 32% when it starts 4-6 points above the 3rd; never when the gap exceeds 8 points. The rule S looked at the
  leader only. **Confirmed on new scenarios, see below.**
- **The effect is not linear.** Up to 30% of leavers the average share of voters with an acceptable finalist stays above
  sincere voting in every case; at 50% it is below in every case (-0.4 to -3.5 points).
- **The average loss comes from the final step.** With everyone a leaver, commitment alone changes little; adding the final step
  turns the average gain (+1.0 to +4.2) into a loss (-0.9 to -2.1). About a third of voters then decide at once on the same poll.
- **But it is not the only danger.** With full commitment (h = 1) or faster decisions (rate 0.5 or 1), few or no voters
  are left for the final step and the leader misses the runoff more often in case A (43-72%).

- **In case A at realistic shares the final step matters little** (not so in B-D when r < 1, see H5): 20% of leavers, the 2nd misses the runoff in 11.7% of
  campaigns without it, against 13.2% with it.

## Confirmation: the 2nd is the one exposed

`experiments/confirm_second.py`, 400 new case A scenarios, 10 new seeds, 20% of leavers, rules fixed beforehand. All met.

| | tau = 0.4 | tau = 0.2 |
|---|---|---|
| The 2nd misses the runoff | 10.5% [8.1, 13.0] | 6.9% [5.0, 8.9] |
| The leader misses it | 3.9% [2.6, 5.2] | 2.2% [1.2, 3.4] |
| Difference | 6.6 [4.0, 9.3] | 4.7 [2.6, 7.0] |
| The 2nd, starting 4-6 points above the 3rd | 24.7% | 18.3% |
| 6-8 points | 6.1% | 0.3% |
| Over 8 points | 0.3% | 0% |

With r = 0.2 the 2nd misses it in 8.7% (tau 0.4) and 6.1% (tau 0.2). The first estimate (13.2%) was a little high.

## Does it depend on the settings?

`experiments/robust_second.py`: 200 new case A scenarios per context, 20% of leavers, one setting changed at a time,
rule fixed beforehand (the 2nd misses the runoff more often than the leader, 95% interval of the difference above 0).
Tables: `results/robust_second*.csv`.

- **Holds in 15 of 19 settings:** the reference, margins of 4, 6 and 8 points, probability, faster decisions, h = 1, 6, 8 and 12
  candidates, other spreads, random placement.
- **Not established in 4:** margin 2, rate 0.05, h = 0.1 and h = 0.25. The 2nd is still higher in each, but the interval
  includes 0. In the last three more voters are left for the final step, which also exposes the leader.
- **Control added afterwards, with no leavers** (`experiments/robust_second_control.py`): in all 19 settings, leaving raises the 2nd's
  risk (by 5 to 17 points) and the leader's (by 2 to 8), every interval above 0.
- The expectation that a wider margin would protect a 2nd with a small lead was wrong. At 6 and 8 points desertion
  alone already knocks out the 2nd in 12 and 21% of campaigns; leaving adds to it.

## Limits

One campaign setting varied at a time, not the full grid. "Leavers" are a share of all voters, drawn at random. Exact polls: configuration 6 relaxes this.
