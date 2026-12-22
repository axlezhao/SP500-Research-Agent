# S&P 500 Research Agent

[![CI](https://github.com/axlezhao/SP500-Research-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/axlezhao/SP500-Research-Agent/actions/workflows/ci.yml)

An end-to-end research platform for S&P 500 stocks, built entirely on free public data. It brings together three disciplines in one codebase:

- **Data science:** point-in-time features from prices, SEC filings, earnings releases and macro data; a ranked target; fitted models compared walk-forward against a fixed-sign anomaly baseline, with an untouched holdout.
- **Quant research:** out-of-sample portfolio backtests with per-stock trading costs, cost-aware and factor-neutral construction, and attribution on home-made and Fama-French factors, with every result deflated for the number of configurations tried.
- **AI agent:** an LLM (DeepSeek or Claude) that answers research questions by calling 15 tools over the data, the model, the backtest, and live news and SEC filings.

All of it is served through a web dashboard: a FastAPI backend and a React + TypeScript frontend.

![Tour of the dashboard: overview, stock page, the research agent answering live, backtest and model lab](docs/media/tour.gif)

## What it found

Can free public data rank S&P 500 stocks well enough to beat the index after costs? **Not in the original setup.** Over May 2020 to September 2026, out of sample (run of 2 October 2026, before the research overhaul; the [December 2026 report](#research-report-december-2026) below covers what changed since):

| Portfolio (5-day rebalance) | CAGR | Sharpe | Alpha vs. 4 factors (t) |
|---|---|---|---|
| Model's top 20% | 13.8% | 0.62 | −2.8% (−1.0) |
| Long top 20%, short bottom 20% | −2.6% | −0.10 | −1.5% (−0.4) |
| S&P 500 (SPY) | 17.6% | 0.92 | — |

- **Costs explain the gap.** Before costs, the top-20% portfolio earned 17.6% a year, the same as the index; trading every week then costs 3.8% a year.
- **Other setups don't change that.** A monthly horizon and sector-neutral portfolios were also tested; none shows alpha distinguishable from zero.

[Read the full findings →](docs/FINDINGS.md)

## Research report: December 2026

**Question.** On prices alone, the model's long-short portfolio lost 12% a year. Was the ranking worthless, or was something hiding it? And would more machine learning help?

**Answer.** Something was hiding it. The ranking was largely a bet on calm, low-beta stocks, and that bet lost money in a rising market. With the bet removed, a small ranking ability shows up and the losses stop, but **there is still no tradable edge**: alpha is zero and the long-only portfolio still trails an equal-weight one. Gradient boosting and neural networks didn't beat a simple linear model.

### Data and method

- **Data:** daily Yahoo prices for 465 current S&P 500 members, each used only from the date it joined the index. Price signals only: no SEC fundamentals, earnings or macro data.
- **Test:** the pipeline's own walk-forward run on data from 2014, refit every quarter, tested out of sample from July 2019 to December 2024, after costs (10 bps for the median stock). The 2025 holdout was not touched.
- **IC** is the average daily rank correlation between scores and later returns; t-stats are Newey-West, and |t| above 2 is the usual bar.

### What changed

1. **Neutral scores.** Each day's market-beta and volatility tilts are regressed out of the scores before stocks are ranked.
2. **Tradable returns.** Labels and ICs start at the next session's close, when the portfolio can buy, instead of at the signal's own close.
3. **A balanced composite.** The baseline averages signals within six families first, so four versions of "low risk" no longer count four times.
4. **Slower trading.** An optional portfolio of four overlapping tranches replaces a quarter of its holdings each week.

### Results

| | Before | After | After, with four tranches |
|---|---|---|---|
| Selected model | random forest | composite | composite |
| Rank IC (t) | 0.004 (0.4) | 0.014 (2.0) | same |
| Beta, top fifth minus bottom fifth | −0.39 | 0.01 | same |
| Long-short CAGR | −12.4% | +0.3% | +2.7% |
| Long-short Sharpe | −0.71 | 0.08 | 0.32 |
| Long-short cost drag per year | 3.9% | 3.9% | 2.1% |
| Long-only minus equal-weight, CAGR | −5.1% | −2.1% | −0.4% |

The "before" IC is measured as it was then, from the signal's own close.

**Neutral scores did almost all of the work.** Switching the changes on one at a time for the composite, which learns nothing from returns:

| Composite | Score | Rank IC (t) | Long-short CAGR | With four tranches |
|---|---|---|---|---|
| Every signal weighted equally | raw | 0.002 (0.2) | −14.3% | −13.6% |
| Balanced by family | raw | 0.004 (0.4) | −13.1% | −12.5% |
| Every signal weighted equally | neutral | 0.015 (1.9) | +1.0% | +2.5% |
| Balanced by family | neutral | 0.014 (2.0) | +0.3% | +2.7% |

Balancing the families made little difference, and slower trading helped more once the scores were neutral.

### Does more machine learning help?

No, not on this data. Each model was refit every year on data from 2006 and tested on 2010 to 2024, on neutral scores and the same portfolio rules:

| Model | Rank IC (t) | Long-short Sharpe | With four tranches |
|---|---|---|---|
| Ridge (linear) | 0.004 (0.9) | −0.46 | −0.24 |
| Gradient boosting | 0.003 (0.9) | −0.97 | −0.53 |
| Gradient boosting, smaller trees | 0.004 (1.1) | −0.74 | −0.43 |
| Neural network on the same signals | 0.002 (0.5) | −0.73 | −0.35 |
| Neural network on the last 40 daily returns | 0.000 (0.1) | −1.58 | −0.53 |
| Average of ridge, smaller trees and the first network | 0.004 (0.9) | −0.54 | −0.19 |

No model's IC differs reliably from ridge's (every |t| below 1). In the pipeline run above, the composite, which has no fitted signal weights, also beat ridge, random forest and gradient boosting. The limit is the information in the inputs, not the model. (These networks were a one-off test; they aren't part of the pipeline. The t-stats in this table use non-overlapping weeks.)

### Why this isn't an edge yet

- **No alpha.** Against market and momentum factors, long-short alpha is −0.2% a year (t = −0.1). What it earns comes from a momentum tilt (loading 0.37, t = 8.8).
- **It could be luck.** The 95% interval for the long-short CAGR is −6.5% to +7.0%, and the deflated Sharpe ratio is 27%, where 95% would be convincing.
- **It isn't steady.** The IC was 0.039 in 2020 and 0.034 in 2024, and between −0.006 and 0.008 in the other years.
- **The test is flattering.** Companies that left the index are missing, and these changes were chosen after looking at much of the same period.

### What's next

1. A full live run with SEC fundamentals, earnings and former index members, to see whether they add anything to prices.
2. New information before new models: analyst revisions, short interest, or the text of SEC filings. Text is where deep learning could earn its place, as long as the language model hasn't already learned what happened next.
3. One look at the 2025 holdout, only once the setup is final. Two years is short, so even a real but modest edge could easily fail it.

## Quick start

With Docker (nothing else to install):

```bash
cp .env.example .env          # set SEC_USER_AGENT (a contact email SEC requires); an LLM key is optional
docker compose up --build     # first start downloads and builds the data (~4 min), then serves the dashboard
```

Open http://localhost:8000. For an instant start on synthetic data, use `DATA_SOURCE=sample docker compose up --build`.

Without Docker (Python 3.11+, Node 20+):

```bash
pip install -r requirements.txt
cp .env.example .env
python run_pipeline.py                            # download data, run the research, train the model
cd web && npm install && npm run build && cd ..   # build the dashboard
sp500-web                                         # http://127.0.0.1:8000
```

See the [user guide](docs/GUIDE.md) for configuration, the agent and troubleshooting.

## Highlights

**Data**
- **Free sources:** Wikipedia (index membership history), Yahoo Finance (prices), SEC EDGAR (fundamentals, industry codes, earnings-release dates and, optionally, insider trades), FRED (VIX, Treasury yields), Kenneth French's factor library, and Yahoo RSS or Finnhub (news). All cached, with a data-quality report.
- **No look-ahead:** SEC figures are used as first reported, only from the day after filing; earnings surprises from the moment the release reached the market. The model trains and trades only on stocks that were index members on each date. A test rebuilds every feature on truncated data and checks nothing changes.
- **Survivorship and data cleaning:** former members get a sector from their SEC industry code, never a placeholder; stocks that stop trading stay in the backtest to their last price (with a delisting return for failures); "N days ago" counts trading sessions across data gaps. Recycled tickers, such as SunTrust's old symbol now used by another company, are detected and dropped.

**Research**
- **Signals:** short-term reversal within industry, industry and residual momentum, earnings surprise and announcement returns, beta, idiosyncratic volatility, MAX, 52-week high, value, gross profitability, accruals, asset growth, net issuance and insider buying, each ranked within its date.
- **Target and models:** the percentile of each stock's volatility-scaled return from the next session's close (what the portfolio can earn), learned by ridge, random forest and gradient boosting regressors; chosen by the rank IC's Newey-West t-stat; a fixed-sign composite of known anomalies, balanced across signal families, as the baseline to beat.
- **Neutral scores:** each day's market-beta and volatility tilts are regressed out before ranking, in research and in the live ranking, so results measure stock selection rather than a bet on calm stocks.
- **Walk-forward validation:** refit every quarter, hyperparameters tuned inside each training window, training on non-overlapping dates, a gap as long as the horizon, and an untouched holdout from 2025 that is scored once and logged.
- **Diagnostics:** calibration, permutation importance, single-signal ICs, IC by year, sector and size, and IC decay from 1 to 63 days.
- **Seven research setups** compared on every run: 5- or 21-day horizon, yes/no or ranked target, neutral or raw score, against all members or the stock's own sector.
- **Backtest:** next-day execution; per-stock costs scaled by estimated bid-ask spreads, and borrow fees; buffer zones, score smoothing and overlapping tranches; a cvxpy optimiser with a Ledoit-Wolf risk model that is neutral to beta, size and value; staggered start days; the equal-weight universe and the S&P 500 as benchmarks.
- **Is it luck?** Bootstrap confidence intervals, the deflated Sharpe ratio, the probability of backtest overfitting, and factor attribution with Newey-West t-stats on both home-made and Fama-French factors.

**Agent and app**
- **Research agent:** 15 tools including point-in-time fundamentals, live SEC filings and news, market conditions and the model's own evidence. Prompted to ground every number in a tool result and to state the model's limits.
- **Dashboard:** overview, screener, stock pages with TradingView charts, a chat that streams each tool call as it happens, and backtest, model and data views. Light and dark themes, ⌘K search, works on phones.
- **Engineering:** 229 offline tests; GitHub Actions runs them, builds the dashboard and smoke-tests the Docker image. A demo mode caps LLM cost for public deployments.

## Screenshots

| | |
|---|---|
| ![Overview](docs/media/overview.png) | ![Stock page](docs/media/stock.png) |
| ![Research agent](docs/media/agent.png) | ![Backtest](docs/media/backtest.png) |
| ![Model lab](docs/media/model-lab.png) | ![Screener](docs/media/screener.png) |

## Documentation

| Document | What's in it |
|---|---|
| [User guide](docs/GUIDE.md) | Installation, data sources and keys, pipeline options, the dashboard, the agent, troubleshooting |
| [Architecture](docs/ARCHITECTURE.md) | How data flows, the point-in-time rules, modelling and validation, backtest and attribution, agent design, API, tests |
| [Findings](docs/FINDINGS.md) | The research question, method, results, everything that was tried and why it fell short |
| [Deployment](docs/DEPLOY.md) | Putting a public demo online, and the data-licensing and cost decisions involved |
| [Roadmap](docs/ROADMAP.md) | What's done and what could come next |

## Tech stack

**Python:** pandas, scikit-learn, SciPy, cvxpy, FastAPI, yfinance, requests, the OpenAI SDK (for DeepSeek) and the Anthropic SDK. **Frontend:** React 19, TypeScript, Vite, Tailwind CSS 4, TanStack Query, Recharts, TradingView Lightweight Charts. **Ops:** Docker, GitHub Actions, pytest.

---

For education and research only. Nothing here is investment advice.
