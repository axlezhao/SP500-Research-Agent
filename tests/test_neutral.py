"""Neutral scores, tradable labels, the family composite and overlapping tranches."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sp500_agent.backtest import BacktestConfig, run_backtest
from sp500_agent.config import NEUTRAL_EXPOSURES, PRODUCTION_SPEC, ResearchSpec
from sp500_agent.features import PRICE_RANKED, add_cross_sectional_features, forward_returns
from sp500_agent.model import COMPOSITE_FAMILIES, COMPOSITE_SIGNS, make_pipeline, predict_score, score_latest, train_final_model
from sp500_agent.neutral import MIN_NEUTRAL_NAMES, neutralize_scores
from sp500_agent.validation import walk_forward


def _scores(n_dates=6, n=60, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "date": np.repeat(pd.bdate_range("2024-01-01", periods=n_dates), n), "ticker": [f"S{i:02d}" for i in range(n)] * n_dates,
        "beta_252_z": rng.normal(size=n * n_dates), "volatility_20d_z": rng.normal(size=n * n_dates),
    })
    skill = rng.normal(size=len(frame))
    return frame.assign(skill=skill, score=0.5 - 0.05 * frame["beta_252_z"] - 0.03 * frame["volatility_20d_z"] + 0.01 * skill)


def test_neutral_scores_drop_the_tilt_and_keep_the_skill_and_level():
    frame = _scores()
    frame["neutral"] = neutralize_scores(frame, frame["score"], NEUTRAL_EXPOSURES)
    for _, day in frame.groupby("date"):
        assert abs(np.corrcoef(day["neutral"], day["beta_252_z"])[0, 1]) < 1e-8
        assert abs(np.corrcoef(day["neutral"], day["volatility_20d_z"])[0, 1]) < 1e-8
        assert day["neutral"].mean() == pytest.approx(day["score"].mean())
        assert np.corrcoef(day["neutral"], day["skill"])[0, 1] > 0.95 > 0.5 > np.corrcoef(day["score"], day["skill"])[0, 1]


def test_neutralising_handles_missing_exposures_and_small_groups():
    frame = _scores(n_dates=1)
    assert np.allclose(neutralize_scores(frame.drop(columns=["beta_252_z", "volatility_20d_z"]), frame["score"], NEUTRAL_EXPOSURES), frame["score"])
    assert np.allclose(neutralize_scores(frame, frame["score"], ()), frame["score"])
    few = frame.head(MIN_NEUTRAL_NAMES - 1)
    assert np.allclose(neutralize_scores(few, few["score"], NEUTRAL_EXPOSURES), few["score"])
    frame.loc[:20, "beta_252_z"] = np.nan  # unknown counts as average rather than spreading NaN
    assert np.isfinite(neutralize_scores(frame, frame["score"], NEUTRAL_EXPOSURES)).all()


def test_a_days_neutral_scores_dont_depend_on_other_days():
    frame = _scores()
    full = neutralize_scores(frame, frame["score"], NEUTRAL_EXPOSURES)
    first = frame["date"] == frame["date"].min()
    assert np.allclose(neutralize_scores(frame[first], frame.loc[first, "score"], NEUTRAL_EXPOSURES), full[first])


def test_walk_forward_and_live_ranking_are_both_neutral(live_features):
    spec = ResearchSpec(5, "market", "rank")
    assert spec == PRODUCTION_SPEC and spec.neutral == NEUTRAL_EXPOSURES
    preds = walk_forward(live_features, "ridge", n_splits=3, spec=spec).predictions
    raw = walk_forward(live_features, "ridge", n_splits=3, spec=replace(spec, neutral=())).predictions
    assert np.allclose(preds["raw_probability"], raw["probability"])  # same model, only the ranking differs
    z = live_features[["date", "ticker", "volatility_20d_z"]]
    joined = preds.merge(z, on=["date", "ticker"])
    tilt = lambda col: joined.groupby("date")[[col, "volatility_20d_z"]].corr().iloc[0::2, 1].abs().mean()  # noqa: E731
    assert tilt("probability") < 1e-6 < tilt("raw_probability")

    bundle = train_final_model(live_features, "ridge", model_path=None, spec=spec, tune=False)
    latest = score_latest(live_features, bundle)
    assert abs(np.corrcoef(latest["model_probability"], latest["volatility_20d_z"])[0, 1]) < 1e-6
    assert latest["model_probability"].is_monotonic_decreasing
    del bundle["spec"]["neutral"]  # a model saved before scores were neutralised keeps its own ranking
    old = score_latest(live_features, bundle)
    assert np.allclose(old["model_probability"], old["raw_probability"])


def test_labels_ignore_the_move_before_the_portfolio_can_enter():
    dates = pd.bdate_range("2024-01-01", periods=12)
    frames = []
    for i in range(6):
        close = np.full(12, 100.0)
        close[1:] *= 1.0 + 0.10 * (i == 0)  # stock 0 jumps on the entry day itself, before the position is opened
        close[4:] *= 1.0 + 0.01 * i  # then the others drift in order
        frames.append(pd.DataFrame({"ticker": f"S{i}", "date": dates, "close": close}))
    prices = pd.concat(frames, ignore_index=True)
    features = pd.concat([prices, forward_returns(prices)], axis=1).assign(volatility_20d=0.2, **{col: 0.0 for col in PRICE_RANKED if col != "volatility_20d"})
    day = add_cross_sectional_features(features).query("date == @dates[0]").set_index("ticker")
    assert day.loc["S0", "future_return_5d"] > 0.09 and day.loc["S0", "tradable_return_5d"] == pytest.approx(0.0)
    assert day["target_rank_market_5d"].idxmin() == "S0" and day["target_rank_market_5d"].idxmax() == "S5"
    assert day.loc["S0", "target_beat_median_5d"] == 0 and day.loc["S0", "target_up_5d"] == 0


def test_composite_families_carry_equal_weight():
    assert len(COMPOSITE_SIGNS) == sum(len(f) for f in COMPOSITE_FAMILIES.values())  # no signal in two families
    rng = np.random.default_rng(0)
    n = 20_000
    risk = rng.normal(size=n)
    X = pd.DataFrame({col: sign * (0.8 * risk + 0.6 * rng.normal(size=n)) for col, sign in COMPOSITE_FAMILIES["low_risk"].items()})
    X["gross_profitability_z"] = rng.normal(size=n)
    pipeline = make_pipeline("composite", list(X.columns), [], kind="rank").fit(X, np.zeros(n))
    scores = pd.Series(predict_score(pipeline, X)).rank()
    low_risk = X[list(COMPOSITE_FAMILIES["low_risk"])].mul(pd.Series(COMPOSITE_FAMILIES["low_risk"])).mean(axis=1)
    assert scores.corr(low_risk.rank()) == pytest.approx(scores.corr(X["gross_profitability_z"].rank()), abs=0.03)
    assert np.allclose(pd.Series(predict_score(pipeline, X)).quantile([0.1, 0.5, 0.9]), [0.1, 0.5, 0.9], atol=0.02)
    nothing = make_pipeline("composite", ["ma_gap_50d_z"], [], kind="rank").fit(X.assign(ma_gap_50d_z=risk), np.zeros(n))
    assert np.allclose(predict_score(nothing, X.assign(ma_gap_50d_z=risk)), 0.5)


def _predictions(n_dates=200, n=50, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    return pd.DataFrame({
        "date": np.repeat(dates, n), "ticker": [f"S{i:02d}" for i in range(n)] * n_dates,
        "probability": rng.uniform(size=n * n_dates), "tradable_return": rng.normal(0, 0.03, n * n_dates),
    })


def test_overlapping_tranches_trade_about_a_quarter_as_much():
    preds = _predictions()
    weekly = run_backtest(preds, BacktestConfig()).summary.set_index("strategy")
    slow = run_backtest(preds, BacktestConfig(tranches=4)).summary.set_index("strategy")
    for name in ["long_only", "long_short"]:
        assert slow.loc[name, "avg_turnover"] == pytest.approx(weekly.loc[name, "avg_turnover"] / 4, rel=0.1)
    assert slow.loc["benchmark", "avg_turnover"] == pytest.approx(weekly.loc["benchmark", "avg_turnover"])


def test_tranche_returns_are_the_average_of_the_portfolios_still_held():
    preds = _predictions(n_dates=15)  # three rebalances
    preds["tradable_return"] = np.where(preds["ticker"] < "S10", 0.02, 0.0)
    dates = np.sort(preds["date"].unique())[::5]
    returns = run_backtest(preds, BacktestConfig(tranches=2, cost_bps=0)).returns
    expected = [preds[preds["date"] == d].nlargest(10, "probability")["tradable_return"].mean() for d in dates]
    assert returns["long_only"].iloc[0] == pytest.approx(expected[0])  # fully invested from the start
    assert returns["long_only"].iloc[1] == pytest.approx((expected[0] + expected[1]) / 2, abs=2e-4)  # drift moves weights slightly
    assert returns["long_only"].iloc[2] == pytest.approx((expected[1] + expected[2]) / 2, abs=2e-4)


def test_ageing_tranches_sell_stocks_that_left_the_universe():
    preds = _predictions(n_dates=30)
    first = preds[preds["date"] == preds["date"].min()].nlargest(10, "probability")["ticker"].iloc[0]
    gone = preds[~((preds["ticker"] == first) & (preds["date"] > preds["date"].min()))].copy()
    gone["tradable_return"] = 0.01
    returns = run_backtest(gone, BacktestConfig(tranches=4, cost_bps=0)).returns
    assert np.allclose(returns["long_only"], 0.01)  # still fully invested: the proceeds were reinvested
    assert np.allclose(returns["long_short"], 0.0, atol=1e-12)
    with pytest.raises(ValueError, match="tranches"):
        run_backtest(gone, BacktestConfig(tranches=2, construction="optimizer"), daily_returns=pd.DataFrame())
