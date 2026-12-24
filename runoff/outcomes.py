"""What is measured at the end of a run ("What is measured", section 1 of the document)."""
from __future__ import annotations

import numpy as np

from .simulate import runoff_pair


def outcomes(scenario, votes, reading=None):
    shares = scenario.shares(votes)
    ranked = np.sort(shares)[::-1]
    pair = list(runoff_pair(shares))
    everyone = np.arange(len(votes))
    out = dict(
        first=pair[0], second=pair[1],
        hhi=((shares / 100) ** 2).sum(),
        outside_top3=ranked[3:].sum(),
        sf_ratio=ranked[3] / ranked[2],
        favourite=100 * (votes == scenario.favourite).mean(),
        acceptable_finalist=100 * scenario.acceptable[:, pair].any(axis=1).mean(),
        # Built in: must be 100 in every run.
        acceptable_vote=100 * scenario.acceptable[everyone, votes].mean())
    if reading is not None:
        out["can_qualify"] = int(reading(shares).can_qualify.sum())
    return out
