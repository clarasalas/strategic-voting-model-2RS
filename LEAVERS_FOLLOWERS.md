# False safety, and leavers against followers (25 Dec 2026)

800 new scenarios, 1,456,000 campaigns, polls with sampling noise (n = 1,000), margin 3, tau = 0.4. Rules fixed beforehand in
`experiments/leavers_followers.py`; table in `results/leavers_followers.csv`. Close races = cases B, C, D.
A follower whose favourite does not look safe votes for an acceptable candidate who does.

## Against the rules

- **FS confirmed for the four errors.** What 20% of leavers add to the 2nd's risk of missing the runoff, close races:

  | Polls | Nobody leaves | 20% willing to leave | Added |
  |---|---|---|---|
  | Right on average | 39.0% | 38.9% | -0.1 [-1.5, 1.2] |
  | 2nd overstated by 2 | 38.3% | 53.4% | 15.0 [13.0, 17.2] |
  | 2nd overstated by 4 | 32.1% | 74.7% | 42.6 [39.9, 45.4] |
  | 3rd understated by 2 | 35.1% | 45.1% | 10.0 [8.1, 11.9] |
  | 3rd understated by 4 | 20.4% | 53.6% | 33.3 [30.5, 36.0] |

  With seven settings changed one at a time and the two 2-point errors, it holds in 13 of 14 checks (not with a 6-point margin and the 3rd
  understated). With polls right on average, leavers add nothing in close races; they add 6.8 points in case A.
- **F1 met for the four errors** (20% of followers lower the 2nd's risk by 16 to 52 points), not when polls are right on average (-1.5 [-3.5, 0.3]).
- **F2: a balance.** Break-even against 20% of leavers takes 20% of followers for three errors, 30% for the 3rd understated by 4.
  The shares tested are coarse: the crossing lies between 10 and 20% for those three, and just above 20% for the last.
  With polls right on average there is no added danger to cancel, so its break-even (5%) means nothing.
- **FB not met.** For the two 2-point errors, letting voters see how others react changes the 2nd's risk by -2.5 and +2.5 points, under the 5
  fixed beforehand. The basic false-safety effect does not need feedback.

## Exploratory

- Feedback matters elsewhere, in both directions: it raises the 2nd's risk by 9.9 points when polls are right on average, and lowers it by 13.3
  and 10.4 points for the two 4-point errors, where voters partly correct the mistake.
- With wrong polls, 20% of leavers and 20% of followers together give more voters an acceptable finalist than either alone or neither
  (2nd overstated by 4: +3.5 points against sincere voting; neither +2.4, followers +2.3, leavers +1.1).
- Sampling noise softens the danger: without it, the 2-point errors add 44 and 38 points.

## Limits

The same error in every poll. Shares of leavers and followers are assumed, drawn at random and independently. Numbers are the model's,
not predictions.
