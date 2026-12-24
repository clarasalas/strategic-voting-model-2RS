"""Tables from the first look: measures defined in first_look.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def excess(a, b):
    """Per line-up, from pair codes (line-up, seed): disagreement between minus within."""
    n = a.shape[1]
    off = ~np.eye(n, dtype=bool)
    ne = lambda x, y: (x[:, :, None] != y[:, None, :])[:, off].mean(axis=1)
    return ne(a, b) - (ne(a, a) + ne(b, b)) / 2


def main(path):
    z = np.load(path)
    pair, case = z["pair"], z["case"]
    readings, rules, polls = list(z["readings"]), list(z["rules"]), list(z["polls"])
    groups = [(c, case == c) for c in "ABCD"]
    flips = pair != z["sincere_pair"][:, None, None, None, None]
    summary, compare = [], []
    for p, poll in enumerate(polls):
        for r, rule in enumerate(rules):
            for v, reading in enumerate(readings):
                for c, m in groups:
                    summary.append(dict(
                        poll=poll, rule=rule, reading=reading, case=c,
                        flip=flips[m, p, r, v].mean(),
                        away=z["away"][m, p, r, v].mean(),
                        hhi_change=(z["hhi"][m, p, r, v].mean(axis=1) - z["sincere_hhi"][m]).mean()))
            pairs = ([(f"margin {d}", f"probability {d}") for d in (2, 3, 4, 6, 8)]
                     + [("rank m=3", f"margin {d}") for d in (2, 3, 4, 6, 8)]
                     + [("rank m=3", f"probability {d}") for d in (2, 3, 4, 6, 8)]
                     + [("rank m=2", "rank m=3"), ("margin 2", "margin 8"),
                        ("probability 2", "probability 8")])
            for x, y in pairs:
                a, b = (pair[:, p, r, readings.index(k)] for k in (x, y))
                e, d = excess(a, b), (a != b).mean(axis=1)
                for c, m in groups:
                    se = e[m].std(ddof=1) / np.sqrt(m.sum())
                    compare.append(dict(poll=poll, rule=rule, first=x, second=y, case=c,
                                        differ=d[m].mean(), excess=e[m].mean(), se=se))
    s, k = pd.DataFrame(summary), pd.DataFrame(compare)
    out = ROOT / "results"
    s.round(4).to_csv(out / "first_look_summary.csv", index=False)
    k.round(4).to_csv(out / "first_look_comparisons.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    for poll in polls:
        for name in ("flip", "away"):
            print(f"\n== {name}, {poll} polls")
            print(s[s.poll == poll].pivot_table(index=["rule", "reading"], columns="case", values=name, sort=False).round(3))
        print(f"\n== excess, {poll} polls")
        print(k[k.poll == poll].pivot_table(index=["rule", "first", "second"], columns="case", values="excess", sort=False).round(3))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/raw/first_look.npz")
