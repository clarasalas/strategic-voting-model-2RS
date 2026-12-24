"""First look: does the way voters read a poll change who reaches the runoff?

Written before the first run (24 Dec 2026).

Design. 200 line-ups in each of the four cases, 20 seeds, the 20-period campaign. Three readings
(rank, margin, probability) at every width, margin and probability at matched widths; three rules
(desertion, re-checking, leaving, the last with every voter a leaver and with one in five); exact
and noisy polls. All models share the same line-ups and random draws.

Measures, per line-up, on the pair of candidates who qualify:
  flip      share of seeds where the pair differs from sincere voting;
  differ    share of seeds where two readings give different pairs, same random numbers;
  excess    disagreement between readings beyond luck: P(pairs differ) between two readings minus
            the mean of the same within each reading, across independent seeds. Unbiased; 0 if the
            two readings give the same distribution of pairs.

What would make perception interesting (convention, fixed in advance):
  1. margin and probability at matched width: excess >= 0.10 on average in at least one case;
  2. rank against margin: excess >= 0.10 in a case where it is not built in (B, C or D);
  3. the reading matters at least as much as its width (excess between readings >= excess between
     the narrowest and widest margin).
Built in, not findings: in case A, margin with delta <= 4 deserts nobody and rank with m = 3 sends
deserters to a distant third; rank has no safe candidate, so nobody can leave under rank.

    python experiments/first_look.py [--per-case 200] [--seeds 20] [--jobs 8]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from runoff.perception import Margin, Probability, Rank, matched_sigma
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign, runoff_pair

WIDTHS = (2, 3, 4, 6, 8)
READINGS = ([(f"rank m={m}", Rank(m)) for m in (2, 3)]
            + [(f"margin {d}", Margin(d)) for d in WIDTHS]
            + [(f"probability {d}", Probability(matched_sigma(d))) for d in WIDTHS])
RULES = (("desertion", "desertion", 1.0), ("rechecking", "rechecking", 1.0),
         ("leaving, all", "leaving", 1.0), ("leaving, 1 in 5", "leaving", 0.2))
POLLS = ("exact", "noisy")

_draws = None


def _init(n_seeds):
    global _draws
    _draws = [Draws.from_seed(1000 + i) for i in range(n_seeds)]


def one_scenario(s):
    """pair, concentration, share voting away from their favourite: (poll, rule, reading, seed)."""
    shape = (len(POLLS), len(RULES), len(READINGS), len(_draws))
    pair, hhi, away = np.zeros(shape, np.int16), np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for index in np.ndindex(shape):
        p, r, v, d = index
        c = campaign(s, READINGS[v][1], RULES[r][1], _draws[d], POLLS[p], leaver_share=RULES[r][2])
        a, b = runoff_pair(c.outcome)
        pair[index] = a * s.n_candidates + b
        hhi[index] = ((c.outcome / 100) ** 2).sum()
        away[index] = (c.votes != s.favourite).mean()
    return pair, hhi, away


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-case", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(ROOT / "results/raw/first_look.npz"))
    a = ap.parse_args()
    scenarios = draw_scenarios(a.per_case, seed=20261224)
    t = time.time()
    with Pool(a.jobs, _init, (a.seeds,)) as pool:
        done = pool.map(one_scenario, scenarios, chunksize=1)
    pair, hhi, away = (np.stack(x) for x in zip(*done))
    sincere = [runoff_pair(s.shares(s.favourite)) for s in scenarios]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out, pair=pair, hhi=hhi, away=away,
        sincere_pair=[x * s.n_candidates + y for (x, y), s in zip(sincere, scenarios)],
        sincere_hhi=[((s.shares(s.favourite) / 100) ** 2).sum() for s in scenarios],
        case=[s.case for s in scenarios], fragmented=[s.fragmented for s in scenarios],
        start=[s.start for s in scenarios], positions=[s.positions for s in scenarios],
        readings=[n for n, _ in READINGS], rules=[r[0] for r in RULES], polls=POLLS)
    print(f"{pair.size:,} campaigns in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
