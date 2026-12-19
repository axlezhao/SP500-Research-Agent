"""Stock splits: share counts and EPS stay in consistent units, spin-offs don't count as splits, and no future split leaks in."""

import numpy as np
import pandas as pd
import pytest

from sp500_agent.features import add_point_in_time_fundamentals, build_research_features, standardized_surprises
from sp500_agent.sources import sec
from sp500_agent.sources.yahoo import add_raw_close

DATES = pd.bdate_range("2023-01-02", periods=420)
EVENT = DATES[300]
NEXT_FILING = EVENT + pd.Timedelta(days=60)
NO_NEWS = pd.DataFrame(columns=["ticker", "date", "title"])


def _prices(ratio, ticker="A", traded_before=100.0, traded_after=100.0):
    """As Yahoo reports it: close already divided by later split ratios, and the ratio on the event date."""
    after = DATES >= EVENT
    close = np.where(after, traded_after, traded_before / ratio)
    return add_raw_close(pd.DataFrame({"ticker": ticker, "date": DATES, "close": close, "volume": 1e6, "splits": np.where(DATES == EVENT, ratio, 0.0)}))


def _filings(shares_before, shares_after, ticker="A"):
    base = {"ticker": ticker, "revenue_ttm": 2000.0, "net_income_ttm": 500.0, "revenue_growth_yoy": 0.1, "equity": 2000.0, "liabilities": 1000.0}
    return pd.DataFrame([
        {**base, "available_date": DATES[0] - pd.Timedelta(days=30), "shares_outstanding": shares_before},
        {**base, "available_date": EVENT - pd.Timedelta(days=30), "shares_outstanding": shares_before},
        {**base, "available_date": NEXT_FILING, "shares_outstanding": shares_after},
    ])


@pytest.mark.parametrize("recorded, multiplied_shares_by", [
    (10.0, 10.0), (3.0, 3.0), (1.5, 1.5), (0.125, 0.125), (0.3333, 0.3333), (1.998, 1.998),  # real splits; 1.998 is Alphabet, 2014
    (1.253, 1.0), (1.281, 1.0), (1.196, 1.0), (1.324, 1.0), (1.046, 1.0), (0.9535, 1.0),  # spin-offs: GE (twice), MMM, T, IBM, HON
    (1.0, 1.0), (0.0, 1.0), (float("nan"), 1.0),
])
def test_spin_offs_recorded_as_splits_do_not_change_the_share_count(recorded, multiplied_shares_by):
    from sp500_agent.splits import share_split_ratio

    assert share_split_ratio(recorded) == pytest.approx(multiplied_shares_by)


@pytest.mark.parametrize("ratio", [10.0, 0.125])
def test_market_cap_is_continuous_through_a_split(ratio):
    # The company is worth 10,000 throughout: the price is divided by the ratio, the share count multiplied by it.
    prices = _prices(ratio, traded_before=100.0, traded_after=100.0 / ratio)
    out = add_point_in_time_fundamentals(prices, _filings(100.0, 100.0 * ratio)).set_index("date")
    assert np.allclose(out["market_cap"], 10_000)  # before the split, before the next filing, and after it
    assert np.allclose(out["pe_ratio"], 20) and np.allclose(out["book_to_market"], 0.2)
    assert np.allclose(out["net_issuance"].dropna(), 0) and out["net_issuance"].notna().any()


def test_spin_off_keeps_the_reported_share_count():
    # GE-style: the price falls from 125.3 to 100 as a business leaves; the 100 shares are still 100 shares.
    prices = _prices(1.253, traded_before=125.3, traded_after=100.0)
    assert np.allclose(prices.loc[prices["date"] < EVENT, "raw_close"], 125.3)
    out = add_point_in_time_fundamentals(prices, _filings(100.0, 100.0)).set_index("date")
    assert np.allclose(out.loc[out.index < EVENT, "market_cap"], 12_530)
    assert np.allclose(out.loc[out.index >= EVENT, "market_cap"], 10_000)
    assert np.allclose(out["net_issuance"].dropna(), 0)


def test_share_count_carried_into_a_later_filing_keeps_its_own_date():
    # A filing after the split that reports no share count: the old, pre-split count is still the latest known.
    filings = _filings(100.0, 100.0).assign(shares_filed=EVENT - pd.Timedelta(days=30))
    out = add_point_in_time_fundamentals(_prices(10.0, traded_after=10.0), filings).set_index("date")
    assert out["market_cap"].iloc[-1] == pytest.approx(10_000)


def _fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "accn": filed}


def test_fundamentals_record_when_the_share_count_was_filed():
    facts = {"facts": {
        "us-gaap": {"StockholdersEquity": {"units": {"USD": [
            {"end": "2024-03-31", "val": 10, "filed": "2024-05-01", "form": "10-Q", "accn": "a"},
            {"end": "2024-06-30", "val": 12, "filed": "2024-08-01", "form": "10-Q", "accn": "b"},
        ]}}},
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": "2024-04-20", "val": 100, "filed": "2024-05-01", "form": "10-Q", "accn": "a"}]}}},
    }}
    table = sec.point_in_time(facts).set_index("available_date")
    assert table.loc["2024-08-01", "shares_outstanding"] == 100
    assert table.loc["2024-08-01", "shares_filed"] == pd.Timestamp("2024-05-01")


# A company growing EPS by half every year, in today's units; a 10:1 split on 2024-06-10. Each filing reports
# in the units of its day, and the annual figure for 2024 is post-split while its first quarter was filed pre-split.
SPLIT_DAY = pd.Timestamp("2024-06-10")


def _eps_facts():
    rows = []
    for year in range(2020, 2025):
        growth = 1.5 ** (year - 2020)
        quarters = [0.10 * growth, 0.11 * growth + 0.002 * (year % 3), 0.12 * growth, 0.13 * growth]
        ends = pd.to_datetime([f"{year}-03-31", f"{year}-06-30", f"{year}-09-30", f"{year}-12-31"])
        starts = pd.to_datetime([f"{year}-01-01", f"{year}-04-01", f"{year}-07-01", f"{year}-10-01"])
        for start, end, eps in list(zip(starts, ends, quarters))[:3]:
            filed = end + pd.Timedelta(days=35)
            rows.append(_fact(str(start.date()), str(end.date()), eps * (10 if filed < SPLIT_DAY else 1), str(filed.date())))
        filed = ends[3] + pd.Timedelta(days=50)
        rows.append(_fact(f"{year}-01-01", f"{year}-12-31", sum(quarters) * (10 if filed < SPLIT_DAY else 1), str(filed.date()), "10-K"))
    return {"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": rows}}}}}


def _factors(end="2025-03-31", later_split=None):
    dates = pd.bdate_range("2020-01-01", end)
    splits = np.where(dates == SPLIT_DAY, 10.0, 0.0)
    if later_split is not None:
        splits = np.where(dates == pd.Timestamp(later_split), 4.0, splits)
    return add_raw_close(pd.DataFrame({"ticker": "A", "date": dates, "close": 1.0, "splits": splits}))[["ticker", "date", "split_factor"]]


def test_fourth_quarter_eps_is_derived_in_one_unit():
    eps = sec.quarterly_eps(_eps_facts(), _factors()).set_index("period_end")["eps"]
    growth = 1.5**4
    assert eps["2024-03-31"] == pytest.approx(1.0 * growth)  # as first reported: pre-split
    assert eps["2024-12-31"] == pytest.approx(0.13 * growth)  # not annual minus a pre-split first quarter
    assert eps["2023-12-31"] == pytest.approx(1.3 * 1.5**3)
    # The subtraction depends only on splits before the filing, so a cached table survives a later split.
    later = sec.quarterly_eps(_eps_facts(), _factors(later_split="2025-03-20")).set_index("period_end")["eps"]
    assert np.allclose(eps, later)


def test_earnings_surprise_compares_eps_in_the_same_units():
    factors = _factors()
    eps = sec.quarterly_eps(_eps_facts(), factors).assign(ticker="A")
    sue = standardized_surprises(eps, split_factors=factors)
    assert (sue["sue"] > 0).all()  # every quarter grew, before and after the split
    # The same company without a split has the same surprises.
    units = np.where(eps["filed"] < SPLIT_DAY, 10.0, 1.0)
    unsplit = standardized_surprises(eps.assign(eps=eps["eps"] / units))
    assert np.allclose(sue["sue"], unsplit["sue"])


def test_split_handling_uses_nothing_from_the_future():
    tickers = [f"T{i}" for i in range(6)]
    raw = pd.concat([_prices(10.0 if t == "T0" else 1.0, ticker=t, traded_after=10.0 if t == "T0" else 100.0) for t in tickers], ignore_index=True)
    raw["close"] *= 1 + 0.01 * np.sin(np.arange(len(raw)))
    filings = pd.concat([_filings(100.0, 1000.0 if t == "T0" else 100.0, ticker=t) for t in tickers])
    companies = pd.DataFrame({"ticker": tickers, "sector": "Tech"})

    def build(end):
        # Yahoo adjusts closes for splits up to the download date only: undo the ones after `end`.
        known = raw[raw["date"] <= end]
        unadjust = np.where((known["ticker"] == "T0") & (end < EVENT), 10.0, 1.0)
        prices = add_raw_close(known.assign(close=known["close"] * unadjust)[["ticker", "date", "close", "volume", "splits"]])
        return build_research_features(prices, companies, NO_NEWS, pit_fundamentals=filings)

    columns = ["market_cap", "earnings_yield", "book_to_market", "net_issuance", "market_cap_z", "net_issuance_z"]
    full = build(DATES[-1]).set_index(["ticker", "date"])[columns]
    for end in [DATES[290], DATES[310]]:  # the day's download before the split, and between the split and the next filing
        cut = build(end).set_index(["ticker", "date"])[columns]
        assert np.allclose(cut, full.loc[cut.index], equal_nan=True)
