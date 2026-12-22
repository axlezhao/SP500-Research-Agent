"""Remove market-beta and volatility tilts from a cross-section of scores.

A score that is really "prefer calm stocks" carries a large market bet: a long-short portfolio built on
it is short the market, and the market's moves swamp whatever stock-picking skill the score contains.
Regressing each day's scores on that day's exposures and keeping the residual leaves the part of the
ranking that beta and volatility don't explain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# With fewer stocks than this, the regression would fit the scores themselves rather than a tilt.
MIN_NEUTRAL_NAMES = 10


def neutralize_scores(frame: pd.DataFrame, scores, exposures, by="date") -> np.ndarray:
    """Residual of `scores` on the normalised exposures (`<name>_z`) within each date, plus the date's mean score.

    Adding the mean back keeps the scale: the result is still centred where the model's scores were, so it
    reads as the model's probability judged without the stock's risk tilt. A missing exposure counts as
    average (0). `by=None` treats the whole frame as one cross-section. Uses same-day information only.
    """
    scores = np.asarray(scores, dtype=float)
    columns = [f"{name}_z" for name in exposures if f"{name}_z" in frame.columns]
    if not columns or not len(frame):
        return scores
    Z = np.nan_to_num(frame[columns].to_numpy(dtype=float))
    groups = [np.arange(len(frame))] if by is None else frame.groupby(by, sort=False).indices.values()
    out = scores.copy()
    for index in groups:
        if len(index) < MIN_NEUTRAL_NAMES:
            continue
        exposure = Z[index] - Z[index].mean(axis=0)
        mean = scores[index].mean()
        beta = np.linalg.lstsq(exposure, scores[index] - mean, rcond=None)[0]
        out[index] = scores[index] - exposure @ beta
    return np.clip(out, 0.0, 1.0)
