# Configuration 1, 200 scenarios per case (24 Dec 2026)

Desertion, exact polls, tau = 0.4, a few at a time until rest. 369,600 runs, all at rest.
Rules fixed beforehand in `experiments/config_1_large.py`. Tables: `results/config_1_large*.csv`.

- **H2 supported.** Different runoff pairs under margin and probability: 14.4% of runs in case D, 3.8% elsewhere;
  difference 95% interval 8.3 to 12.9 points.
- **R1 not met: probability is not just a robustness check.** Under 5% in cases A to C at 2-4 points, but 6-12% in
  case D there, and up to 31% in case D at 8 points.
- **R2 met: on how many voters move,** rank is within 6-7 points of margin with safe candidates included.
  But not on what it achieves: rank changes the pair in 38% of case A runs (margin: 0%, built in) and has more hits.
- **Exploratory.** Share of moves that were not needed (false alarms / movers), cases B-D: margin 3 points 71-74%;
  rank 66-73%; margin with safe included 90-93%. "Not needed" is hindsight, by group, others' votes in place.
- **Backfire as defined (a mover hurts themselves) is almost 0,** close to built in: deserters only leave a favourite
  who is out. The harm falls on others: in 13-24% of B-D scenarios (margin 3) fewer voters end with an acceptable finalist.
