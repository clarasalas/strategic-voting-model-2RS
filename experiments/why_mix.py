"""Why does a mix of leavers and followers do better? Three explanations, one test each.

1200 NEW scenarios (300 per case, equal weights), 10 new seeds, margin 3, noisy polls (n = 1000), tau = 0.4, default campaign,
the five polls of leavers_followers.py. Joint performance as in confirm_joint.py. The mix is 20% leavers and 20% followers, drawn
independently (4% of voters are both; a voter never does both at once, since one needs a safe favourite and the other does not).

Fixed before running (26 Dec 2026). 95% bootstrap intervals over scenarios, within cases. "Holds" = for all five polls.
  W1. Not just more strategic voters: the mix does better than 40% of leavers alone and than 40% of followers alone. Above 0.
  W2. Not just more votes moved: the mix does better than leavers alone, and than followers alone, at the same share of voters
      away from their favourite, read on the curve of each behaviour alone (shares 0 to 100%, linear between points). Above 0.
      Where a curve never reaches that share, its last point is used and flagged.
  W3. Different people, or just both behaviours? The mix against the same 20% of voters doing both. If the difference is not
      above 0, what helps is having both behaviours around, not that different people have them.
  W4. Is it good that voters differ at all? The best partial mix (10, 20, 30, 50 or 70% of each) against everyone doing both.
      The partial mix is chosen on half of the scenarios and compared on the other half. If the difference is not above 0, a population of identical
      voters who both leave and follow does as well, and "diversity helps" is not the right reading.

    python experiments/why_mix.py
"""
import sys
from dataclasses import replace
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

DRAWS = [Draws.from_seed(700 + s) for s in range(10)]
SAME = [replace(d, follower=d.leaver) for d in DRAWS]             # the leavers are the followers
ALONE, MIXES = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1), (0.1, 0.2, 0.3, 0.5, 0.7, 1)
RUNS = [("none", 0, 0)] + [("leavers", p, 0) for p in ALONE] + [("followers", 0, p) for p in ALONE]
RUNS += [("mix", p, p) for p in MIXES] + [("same voters", p, p) for p in (0.2, 0.5)]


def job(item):
    sid, s = item
    table = by_pair((sid, s)).set_index("pair")
    rows = []
    for error, (kind, b) in ERRORS.items():
        for group, p, q in RUNS:
            for draws in SAME if group == "same voters" else DRAWS:
                c = campaign(s, Margin(3), "leaving", draws, Poll(kind, n=1000, b=b), leaver_share=p, follower_share=q)
                a, z = runoff_pair(c.outcome)
                t = table.loc[100 * a + z]
                rows.append((sid, s.case, error, group, max(p, q), t.end - t.start, t.ceiling - t.start,
                             100 * (c.votes != s.favourite).mean(), 100.0 * (not t.same and t.end < t.start)))
    return rows


def main():
    with Workers() as pool:
        d = pd.DataFrame([r for x in pool.imap_unordered(job, enumerate(draw_scenarios(300, seed=20270102, tolerance=0.4)), 2) for r in x],
                         columns=["scenario", "case", "error", "group", "share", "gain", "possible", "moved", "harmful"])
    d.to_pickle(ROOT / "results/raw/why_mix.pkl")
    print(f"runs {len(d):,}")
    w = d.groupby(["error", "group", "share", "scenario"])[["gain", "possible", "moved", "harmful"]].mean()
    rng = np.random.default_rng(0)
    boot = np.concatenate([rng.integers(0, 300, (3000, 300)) + 300 * k for k in range(4)], axis=1)
    boot = np.vstack([np.arange(1200), boot])                      # row 0 = the estimate itself
    cache = {}

    def get(error, group, share):
        key = (error, group, share)
        if key not in cache:
            x = w.loc[key].sort_index()
            g, m, v = (x[c].to_numpy()[boot] for c in ("gain", "possible", "moved"))
            cache[key] = 100 * g.sum(axis=1) / m.sum(axis=1), v.mean(axis=1)
        return cache[key]

    def ci(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        return f"{v[0]:5.1f} [{lo:.1f}, {hi:.1f}]{' ' if lo > 0 else '*'}"

    print("(* = interval not above 0)\n\nW1. Mix minus 40% of leavers | minus 40% of followers")
    for e in ERRORS:
        mix = get(e, "mix", 0.2)[0]
        print(f"  {e:17s}{ci(mix - get(e, 'leavers', 0.4)[0])} | {ci(mix - get(e, 'followers', 0.4)[0])}")
    print("W2. Mix minus each behaviour alone, at the same share of votes moved")
    for e in ERRORS:
        mix, moved = get(e, "mix", 0.2)
        line = f"  {e:17s}moved {moved[0]:.1f}%  "
        for group in ("leavers", "followers"):
            curve = [get(e, "none", 0)] + [get(e, group, p) for p in ALONE]
            perf, x = np.array([c[0] for c in curve]).T, np.array([c[1] for c in curve]).T
            alone = np.empty(len(mix))
            for i in range(len(mix)):
                o = np.argsort(x[i])
                alone[i] = np.interp(moved[i], x[i][o], perf[i][o])
            line += f"{group} {ci(mix - alone)}{' (beyond its reach)' if moved[0] > x[0].max() else ''}  "
        print(line)
    print("W3. Mix minus the same 20% doing both (and at 50%)")
    for e in ERRORS:
        print(f"  {e:17s}{ci(get(e, 'mix', 0.2)[0] - get(e, 'same voters', 0.2)[0])} | "
              f"{ci(get(e, 'mix', 0.5)[0] - get(e, 'same voters', 0.5)[0])}")
    print("W4. Best partial mix, chosen on even scenarios, minus everyone doing both, on odd ones")
    odd = np.concatenate([2 * rng.integers(0, 150, (3000, 150)) + 1 + 300 * k for k in range(4)], axis=1)
    odd = np.vstack([np.arange(1, 1200, 2), odd])
    for e in ERRORS:
        def part(share, rows):
            x = w.loc[(e, "mix", share)].sort_index()
            return 100 * x.gain.to_numpy()[rows].sum(axis=-1) / x.possible.to_numpy()[rows].sum(axis=-1)
        best = max(MIXES[:-1], key=lambda p: part(p, np.arange(0, 1200, 2)))
        print(f"  {e:17s}best {best}: {ci(part(best, odd) - part(1, odd))}")
    t = pd.DataFrame([dict(error=e, group=g, share=s, performance=get(e, g, s)[0][0], lo=np.percentile(get(e, g, s)[0][1:], 2.5),
                           hi=np.percentile(get(e, g, s)[0][1:], 97.5), moved=get(e, g, s)[1][0], harmful=w.loc[(e, g, s)].harmful.mean())
                      for e in ERRORS for g, *x in RUNS for s in [max(x)]]).round(2)
    t.to_csv(ROOT / "results/why_mix.csv", index=False)
    for col in ("performance", "moved", "harmful"):
        print("\n", col, "\n", t.pivot_table(index=["group", "share"], columns="error", values=col, sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
