"""Build the project page, docs/index.html, from the committed result tables.

    python page/build.py

Edit page/template.html, not docs/index.html. This script only fills in the data: results of
configuration 1 (results/config_1_large*.csv) and one example poll read by the model's own code.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runoff.perception import Margin, Probability, Rank, matched_sigma  # noqa: E402

EXAMPLE = [25, 20.5, 19, 17.5, 8, 5, 3, 2]


def main():
    t = pd.read_csv(ROOT / "results/config_1_large_tau0.4.csv")
    t = t[t.schedule == "few at a time"]
    runs = {}
    for r in t.itertuples():
        runs.setdefault(f"{r.reading}|{r.width}|{r.destination}", {})[r.case] = dict(
            hit=round(r.hit, 1), miss=round(r.miss, 1), moved=round(r.moved, 1),
            wasted=round(r.false_alarm_met + r.false_alarm_lost, 1), flip=round(r.flip, 1),
            gain=round(r.gain, 1), worse=round(r.worse, 1), finalist=round(r.acceptable_finalist, 1))
    b = pd.read_csv(ROOT / "results/config_2_3.csv")
    b = b[(b.schedule == "campaign") & (b.reading == "margin") & (b.width == 3)]
    behaviour = {r.rule: {} for r in b.itertuples()}
    for r in b.itertuples():
        behaviour[r.rule][r.case] = dict(out=round(r.leader_out, 1), gain=round(r.gain, 1))
    mp = pd.read_csv(ROOT / "results/config_1_large_margin_probability_tau0.4.csv")
    poll = np.array(EXAMPLE, float)
    status = lambda v: ["safe" if s else "in" if c else "out" for c, s in zip(v.can_qualify, v.safe)]
    data = dict(runs=runs, behaviour=behaviour, differ=mp.to_dict("records"), poll=EXAMPLE,
                read={"rank": status(Rank(3)(poll)), "margin": status(Margin(3)(poll)),
                      "probability": status(Probability(matched_sigma(3))(poll))})
    html = (ROOT / "page/template.html").read_text()
    assert html.count("__DATA__") == 1
    out = ROOT / "docs/index.html"
    out.write_text(html.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
