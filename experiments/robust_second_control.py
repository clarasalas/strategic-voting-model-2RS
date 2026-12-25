"""Control for robust_second.py, added after seeing it: the same settings with nobody willing to leave.

What leaving adds = risk with 20% of leavers minus risk with none, same scenarios and draws.
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from robust_second import BEHAVIOUR, CONTEXT, DRAWS, ROOT, draw
from runoff.simulate import campaign, runoff_pair


def job(item):
    context, sid, s = item
    order = np.argsort(-s.shares(s.favourite), kind="stable")
    rows = []
    for name, reading, change in BEHAVIOUR if context == "reference" else BEHAVIOUR[:1]:
        for draws in DRAWS:
            for p in (0, 0.2):
                pair = runoff_pair(campaign(s, reading, "leaving", draws, leaver_share=p, **change).outcome)
                rows.append((name if context == "reference" else context, sid, p,
                             100 * (order[0] not in pair), 100 * (order[1] not in pair)))
    return rows


if __name__ == "__main__":
    with Pool() as pool:
        items = [(name, i, s) for name, ss in pool.map(draw, CONTEXT.items(), 1) for i, s in enumerate(ss)]
        rows = [r for x in pool.imap_unordered(job, items, 4) for r in x]
    d = pd.DataFrame(rows, columns=["setting", "scenario", "p", "leader", "second"])
    w = d.groupby(["setting", "scenario", "p"])[["leader", "second"]].mean().unstack("p")
    rng, out = np.random.default_rng(0), []
    for name in [b[0] for b in BEHAVIOUR] + list(CONTEXT)[1:]:
        x, row = w.loc[name], dict(setting=name)
        for c in ("leader", "second"):
            v = (x[c, 0.2] - x[c, 0.0]).to_numpy()
            lo, hi = np.percentile(rng.choice(v, (4000, len(v))).mean(axis=1), [2.5, 97.5])
            row.update({f"{c} p0": x[c, 0.0].mean(), f"{c} p20": x[c, 0.2].mean(), f"{c} added": v.mean(),
                        f"{c} lo": lo, f"{c} hi": hi})
        out.append(row)
    t = pd.DataFrame(out).round(2)
    t.to_csv(ROOT / "results/robust_second_control.csv", index=False)
    print(t.to_string())
