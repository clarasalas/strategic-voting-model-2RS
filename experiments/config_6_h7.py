"""H7, looked at more closely after config_6.py (exploratory; reads its raw runs).

Is the extra change of pair due to leavers, or does re-checking show it too? And who loses?
"""
from pathlib import Path

import numpy as np
import pandas as pd

d = pd.read_pickle(Path(__file__).resolve().parents[1] / "results/raw/config_6.pkl")
d = d[(d.reading == "margin") & (d.h == 0.5) & (d.r == 1)]
print(d[d.poll.isin(["exact", "2nd +2", "2nd +4"])].pivot_table(
    index=["case", "poll"], columns="rule", values=["flip", "second_out", "leader_out", "gain"], sort=False).round(1).to_string())
rng = np.random.default_rng(0)
w = d.groupby(["rule", "poll", "scenario"])[["flip", "second_out"]].mean()
for col in ("flip", "second_out"):
    for b in ("2nd +2", "2nd +4"):
        effect = {r: w.loc[r, b][col] - w.loc[r, "exact"][col] for r in ("desertion", "rechecking", "leaving")}
        v = (effect["leaving"] - effect["rechecking"]).to_numpy()
        lo, hi = np.percentile(rng.choice(v, (4000, len(v))).mean(axis=1), [2.5, 97.5])
        print(col, b, {k: round(x.mean(), 1) for k, x in effect.items()}, f"due to leavers {v.mean():.1f} [{lo:.1f}, {hi:.1f}]")
