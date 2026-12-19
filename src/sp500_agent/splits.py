"""Keep share counts and per-share figures in the same units across stock splits.

A company reports its share count and EPS in the units of the day it files. After a 10:1 split the price
drops to a tenth at once, but the last reported share count stays pre-split until the next filing, up to
three months later. Multiplying the two, or comparing EPS from either side of the split, is off by ten.

`split_factor` (see sources.yahoo.add_raw_close) is the product of all share splits after a date, so
shares x split_factor and EPS / split_factor are in one common unit whatever day they were filed. Only the
ratio between two dates is ever used, which depends on the splits between them and never on later ones.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

# Real splits are ratios of small whole numbers (2:1, 3:2, 1:8). Yahoo also records spin-offs as "splits",
# with ratios such as 1.253 (GE Vernova out of GE): those adjust the price but leave the share count alone.
# The tolerance accepts Alphabet's 1.998 (2014) and rejects GE's 1.253 against 5:4.
MAX_SPLIT_DENOMINATOR = 4
SPLIT_TOLERANCE = 0.0015


def share_split_ratio(ratio: float) -> float:
    """How much a recorded "split" multiplied the share count: the ratio itself, or 1.0 for a spin-off."""
    if not np.isfinite(ratio) or ratio <= 0 or ratio == 1:
        return 1.0
    size = max(ratio, 1 / ratio)  # treat 1:8 like 8:1
    nearest = float(Fraction(size).limit_denominator(MAX_SPLIT_DENOMINATOR))
    return float(ratio) if nearest > 1 and abs(size / nearest - 1) <= SPLIT_TOLERANCE else 1.0


def split_factor_on(tickers: pd.Series, dates: pd.Series, factors: pd.DataFrame) -> pd.Series:
    """The split factor in force for each (ticker, date), aligned to `dates`.

    `factors` has columns ticker, date, split_factor, one row per session. A date between sessions takes the
    session before it; one before the first price takes the first (splits before the price history are not
    known). Tickers without prices get 1.0.
    """
    out = pd.Series(1.0, index=dates.index)
    wanted = pd.DataFrame({"ticker": tickers, "date": pd.to_datetime(dates).astype("datetime64[ns]")}).dropna()
    table = factors[["ticker", "date", "split_factor"]].dropna()
    if wanted.empty or table.empty:
        return out
    table = table.assign(date=pd.to_datetime(table["date"]).astype("datetime64[ns]")).sort_values("date")
    wanted = wanted.rename_axis("_row").reset_index().sort_values("date")
    found = pd.merge_asof(wanted, table, on="date", by="ticker", direction="backward").set_index("_row")
    first = table.drop_duplicates("ticker").set_index("ticker")["split_factor"]
    out.loc[found.index] = found["split_factor"].fillna(found["ticker"].map(first)).fillna(1.0)
    return out
