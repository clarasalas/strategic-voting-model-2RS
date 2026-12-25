# Configurations 2 and 3: re-checking and leaving (24 Dec 2026)

800 scenarios (200 per case), exact polls, tau = 0.4, 537,600 runs. Rules fixed beforehand in
`experiments/config_2_3.py`; table in `results/config_2_3.csv`. Numbers below: margin, 3 points.

## Against the rules

- **H3 supported.** All at once, re-checking does not settle in 78% of B-D scenarios (B 74, C 84, D 76); desertion always settles.
- **C2 not met: both behaviours are kept.** On the campaign, re-checking and desertion send different pairs in 0% (A),
  2.4% (B), 7.6% (C) and 8.2% (D) of runs. Their average outcomes are nearly the same.
- **C3a met.** Leavers erode a safe leader to the safety line: median late lead over the 3rd 2.3 (A) and 2.4 (B) points.
- **C3b refuted.** Leaving was expected to change the pair only where the 3rd is close. In case A, on the campaign,
  it changes the pair in 60% of runs, and still in 39% when the 2nd starts more than 15 points above the 3rd (13 scenarios).

## Exploratory

- Few at a time, re-checking rarely comes to rest (17-27% in B-D), but the pair changes in under 1% of late rounds:
  votes keep moving, the runoff does not.
- Campaign, every voter a leaver: the starting leader misses the runoff in 26-36% of runs (desertion: 0-22%), and
  0.9 to 2.1 points fewer voters have an acceptable finalist than under sincere voting (desertion: 0 to 3.6 more).
- Leaving a favourite who would have qualified: it costs the favourite its place for about 7% of voters and wins a second
  acceptable finalist for at most 0.4%.
- **It depends on the schedule.** Few at a time, without commitment or a final step, leaving gains 1.0 to 4.1 points and
  costs the favourite its place for about 1% of voters. Which part of the campaign does the damage is not tested yet.

## Limits

Everyone is a leaver here: an extreme case, meant to show the mechanism. A share of leavers is configuration 5.
