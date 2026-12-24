# First look, 24 Dec 2026

Question: does the way voters read a poll (rank, margin, probability) change who reaches the runoff?
Design, measures and criteria were fixed in `experiments/first_look.py` before running: 800 line-ups (200 per case),
20 seeds, K = 10, tolerance 0.4, campaign schedule. Numbers: `results/first_look_*.csv`.
"Excess" = disagreement between two readings on the runoff pair, beyond luck.

## Against the criteria (threshold 0.10)

1. **Margin against probability: met on paper, not in substance.** Desertion, noisy polls: at most 0.035 everywhere,
   except case D at the widest setting (8 points), 0.11. Larger with exact polls (up to 0.30, case D, 8 points).
2. **Rank (top 3) against margin: met.** Noisy polls, desertion: 0.19-0.27 in case D at 6-8 points, 0.10 in B at 8.
   0.03-0.07 in C.
3. **Reading against width: mostly not met.** Noisy polls, desertion: rank against margin gives 0.10-0.20 (A),
   0.05-0.10 (B), 0.03-0.07 (C), 0.06-0.27 (D); margin 2 against margin 8 gives 0.22, 0.13, 0.08, 0.25. The top 2
   against the top 3 under rank gives 0.27-0.36, the largest contrast.

## Exploratory (chosen after seeing the results; to be tested on new line-ups)

- **Leaving a safe favourite can upset a race with two clear leaders**, with a threshold in the gap between 2nd and 3rd
  and in the share of leavers; noisy polls lower it (`results/first_look_leaving.csv`).
- **Tolerance:** the pattern of excesses survives tolerance 0.1-0.4, but 0.4 moves too many voters.

## Limits

Conventions, no data. One K, one electorate spread, one destination rule, one campaign calendar; lagged polls not run.
Under rank nobody can leave, and in case A margin (4 points or less, exact polls) deserts nobody: built in.

    python experiments/first_look.py          # about 12 minutes on 8 cores
    python experiments/first_look_tables.py
    python experiments/first_look_checks.py
