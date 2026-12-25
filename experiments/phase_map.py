"""Every share of leavers and of followers: where is strategic voting useful, and where is the result stable?

400 NEW scenarios (100 per case, equal weights), 8 new seeds, margin 3, sampling noise (n = 1000), tau = 0.4, default campaign.
Leavers and followers each 0 to 100% by steps of 10, drawn independently. Three polls: right on average, 3rd understated by 2, 2nd
overstated by 4.
  performance  part of the possible gain obtained (confirm_joint.py); below 0 = worse than sincere voting
  stability    for one race, how often two campaigns that differ only by chance (who decides when, who leaves or follows, who is
               polled) end with the same two finalists: share of the 28 pairs of seeds that agree, averaged over races

Fixed before running (25 Dec 2026). The first three come from why_mix.py, on other scenarios. 95% bootstrap intervals over
scenarios, within cases.
  P1. The border moves with the polls: without followers, the share of leavers at which performance first reaches 0 (linear between
      points; 100 if never) is lower with the 2nd overstated by 4 than with polls right on average. Difference below 0.
  P2. Balance is not enough: 100% of each does worse than 40% of each. Difference below 0 for the three polls.
  P3. Followers help with good polls, and with wrong ones mostly if there are leavers. 50% of followers minus none:
      a) no leavers, polls right on average: above 0; b) no leavers: smaller with the 2nd overstated by 4 than with polls right on
      average; c) 2nd overstated by 4: larger with 30% of leavers than without.
  P4. Stable but bad exists (no earlier result): at least one combination, in at least one poll, with performance below 0 and stability above that of
      nobody leaving or following, both intervals clear. Many cells are searched: a lone cell would not count, two neighbouring ones do.
  S.  Is the border sharp? 2nd overstated by 4, no followers, the same races with 500, 2000 and 8000 voters, with and without sampling
      noise. "Phase diagram" is used only if the largest drop in performance over a 10-point step grows by a quarter or more from
      500 to 8000 voters in both. Otherwise: "map of regimes".

    python experiments/phase_map.py
"""
import sys
from multiprocessing import Pool as Workers
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import config_0_1  # noqa: F401

import numpy as np
import pandas as pd

from collective import by_pair
from leavers_followers import ERRORS
from runoff.perception import Margin
from runoff.polls import Poll
from runoff.scenarios import draw_scenarios
from runoff.simulate import Draws, campaign, runoff_pair

PER_CASE, SEEDS = 100, range(800, 808)
POLLS = ("right on average", "3rd -2", "2nd +4")
SHARES = [k / 10 for k in range(11)]
SIZES = (500, 2000, 8000)
DRAWS = {n: [Draws.from_seed(s, n_voters=n) for s in SEEDS] for n in SIZES}


def job(item):
    sid, versions = item
    rows = []

    def cell(block, size, error, p, q, noise):
        kind, b = ERRORS[error]
        poll = Poll(kind, n=1000, b=b) if noise else Poll(kind, b=b)
        t, pairs = tables[size], []
        for draws in DRAWS[size]:
            a, c = runoff_pair(campaign(versions[size], Margin(3), "leaving", draws, poll, leaver_share=p, follower_share=q).outcome)
            pairs.append(100 * a + c)
        x = t.loc[pairs]
        n = len(pairs)
        _, k = np.unique(pairs, return_counts=True)
        rows.append((sid, versions[size].case, block, size, error, p, q, (x.end - x.start).mean(), (x.ceiling - x.start).mean(),
                     100 * (k * (k - 1)).sum() / (n * (n - 1)), 100 * (~x.same & (x.end < x.start)).mean()))

    tables = {n: by_pair((sid, s)).set_index("pair") for n, s in versions.items()}
    for error in POLLS:
        for p in SHARES:
            for q in SHARES:
                cell("map", 2000, error, p, q, True)
    for size in SIZES:
        for p in SHARES:
            cell("size, noisy", size, "2nd +4", p, 0, True)
            cell("size, no noise", size, "2nd +4", p, 0, False)
    return rows


KEYS = ["block", "voters", "error", "leavers", "followers"]


def border(perf):
    """First share of leavers (in %) at which performance reaches 0, one row per resample."""
    out = np.full(len(perf), 100.0)
    for i, y in enumerate(perf):
        k = np.flatnonzero(y <= 0)
        if len(k):
            j = k[0]
            out[i] = 0 if j == 0 else 10 * (j - 1 + y[j - 1] / (y[j - 1] - y[j]))
    return out


def main():
    sets = {n: draw_scenarios(PER_CASE, seed=20270103, tolerance=0.4, n_voters=n) for n in SIZES}
    items = list(enumerate({n: sets[n][i] for n in SIZES} for i in range(4 * PER_CASE)))
    with Workers() as pool:
        d = pd.DataFrame([r for x in pool.imap_unordered(job, items, 1) for r in x],
                         columns=["scenario", "case", *KEYS, "gain", "possible", "stability", "harmful"])
    d.to_pickle(ROOT / "results/raw/phase_map.pkl")
    print(f"campaigns {len(d) * len(SEEDS):,}")
    w = {k: x.sort_values("scenario") for k, x in d.groupby(KEYS)}
    rng = np.random.default_rng(0)
    boot = np.concatenate([rng.integers(0, PER_CASE, (3000, PER_CASE)) + PER_CASE * k for k in range(4)], axis=1)
    boot = np.vstack([np.arange(4 * PER_CASE), boot])                # row 0 = the estimate itself

    def perf(key):
        x = w[key]
        return 100 * x.gain.to_numpy()[boot].sum(axis=1) / x.possible.to_numpy()[boot].sum(axis=1)

    def stab(key):
        return w[key].stability.to_numpy()[boot].mean(axis=1)

    ci = lambda v: f"{v[0]:6.1f} [{np.percentile(v[1:], 2.5):.1f}, {np.percentile(v[1:], 97.5):.1f}]"
    P = {(e, p, q): perf(("map", 2000, e, p, q)) for e in POLLS for p in SHARES for q in SHARES}
    S = {(e, p, q): stab(("map", 2000, e, p, q)) for e in POLLS for p in SHARES for q in SHARES}

    print("\nP1. Border without followers, % of leavers")
    B = {e: border(np.array([P[e, p, 0] for p in SHARES]).T) for e in POLLS}
    for e in POLLS:
        print(f"  {e:17s}{ci(B[e])}   minus right on average {ci(B[e] - B[POLLS[0]])}")
    print("P2. 100% of each minus 40% of each")
    for e in POLLS:
        print(f"  {e:17s}{ci(P[e, 1, 1] - P[e, 0.4, 0.4])}")
    good, bad = POLLS[0], POLLS[2]
    f = {(e, p): P[e, p, 0.5] - P[e, p, 0] for e in POLLS for p in (0, 0.3)}
    print("P3. 50% of followers minus none")
    print("  a)", ci(f[good, 0]), " b)", ci(f[bad, 0] - f[good, 0]), " c)", ci(f[bad, 0.3] - f[bad, 0]))
    print("P4. Combinations below 0 and more stable than nobody leaving or following")
    for e in POLLS:
        cells = [(round(100 * p), round(100 * q)) for p in SHARES for q in SHARES if np.percentile(P[e, p, q][1:], 97.5) < 0
                 and np.percentile((S[e, p, q] - S[e, 0, 0])[1:], 2.5) > 0]
        print(f"  {e:17s}{len(cells)} {cells}")
    print("S. Largest drop over a 10-point step, 2nd +4, no followers | border | lowest stability")
    for block in ("size, noisy", "size, no noise"):
        for n in SIZES:
            y = np.array([perf((block, n, bad, p, 0)) for p in SHARES]).T
            z = np.array([stab((block, n, bad, p, 0)) for p in SHARES]).T
            print(f"  {block:15s}{n:5d}  {ci(-np.diff(y, axis=1).min(axis=1))} | {ci(border(y))} | {z[0].min():.1f} at {10 * z[0].argmin()}%")
    t = []
    for k, x in w.items():
        a, b = perf(k), stab(k)
        t.append(dict(zip(KEYS, k)) | dict(performance=a[0], lo=np.percentile(a[1:], 2.5), hi=np.percentile(a[1:], 97.5),
                                           stability=b[0], harmful=x.harmful.mean()))
    t = pd.DataFrame(t).round(2)
    t.to_csv(ROOT / "results/phase_map.csv", index=False)
    for col in ("performance", "stability", "harmful"):
        for e in POLLS:
            print(f"\n{col}, {e} (rows leavers, columns followers)")
            print(t[(t.block == "map") & (t.error == e)].pivot(index="leavers", columns="followers", values=col).round(0).astype(int).to_string())


if __name__ == "__main__":
    main()
