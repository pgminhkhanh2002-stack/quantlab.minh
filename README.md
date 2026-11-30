# QuantLab

[![QuantLab CI](https://github.com/pgminhkhanh2002-stack/quantlab.minh/actions/workflows/tests.yml/badge.svg)](https://github.com/pgminhkhanh2002-stack/quantlab.minh/actions/workflows/tests.yml)

**A reproducible quantitative finance research terminal built with Python and Streamlit.**

QuantLab is a technical portfolio project examining how analytical pricing, stochastic
simulation, market risk, constrained optimisation and machine learning interact.
It prioritises transparent assumptions, reproducibility and honest interpretation
over unsupported performance claims.

> **Website status:** This GitHub repository contains the Streamlit application.
> A public deployment is not yet verified. The source repository is not a live demo.

## Research questions

1. How closely do numerical option pricing methods agree with Black Scholes?
2. How do Gaussian and empirical loss risk measures differ?
3. Does one step ahead historical VaR have plausible exception coverage?
4. How does a minimum variance allocation behave out of sample with costs?
5. Does a random forest predict forward realised volatility better than a rolling baseline?

## Features

| Module | Approach | Diagnostics |
| --- | --- | --- |
| Research overview | Synthetic, historical or uploaded returns | Cumulative wealth, annual volatility and drawdown |
| Derivative pricing | Black Scholes, Monte Carlo, implicit Euler PDE | Numerical error and Monte Carlo uncertainty |
| Risk analytics | Empirical VaR, expected shortfall, Gaussian benchmark, GBM | One step ahead Kupiec coverage test |
| Portfolio allocation | Long only maximum Sharpe | Constraints, correlation and feasible portfolio cloud |
| Walk forward | Trailing minimum variance, periodic rebalancing | Out of sample performance, turnover, assumed costs |
| Volatility research | Random forest vs rolling baseline | Chronological holdout, MAE, RMSE |
| Data and methodology | Explicit provenance and limitations | CSV export, model assumptions and technical notes |

## Installation

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/pgminhkhanh2002-stack/quantlab.minh.git
cd quantlab.minh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

Open the local address printed by Streamlit, normally http://localhost:8501.

## Data modes

- **Synthetic experiment:** fully reproducible from a user selected seed and never represented as observed prices.
- **Yahoo Finance history:** historical auto adjusted close prices for 2 to 8 tickers, with overlapping trading dates only. Requires network availability and may fail if the provider changes.
- **CSV upload:** 200 or more rows of daily decimal returns for 2 to 8 assets. A `Date` column is optional, but numeric columns must all represent returns.

Historical price data are not real time quotes. No external credentials are required in synthetic mode.

## Engineering and testing

The `quantlab/` package separates pricing, risk, data acquisition,
portfolio backtesting and forecasting from the Streamlit presentation layer.
`tests/` covers mathematical identities, numerical accuracy, invalid inputs,
look ahead checks, reproducibility and application startup. CI runs on pushes
and pull requests with Python 3.12.

Run the deterministic option benchmark:

```bash
python benchmark.py
```

See [research methodology](docs/methodology.md), [benchmark notes](docs/benchmark.md)
and [architecture](docs/architecture.md).

## Project structure

```text
app.py                       Streamlit research interface
benchmark.py                 Reproducible option benchmark
quantlab/core.py             Options, GBM, portfolio optimisation
quantlab/analytics.py        Portfolio diagnostics and risk tests
quantlab/backtest.py         Out of sample minimum variance strategy
quantlab/research.py         Synthetic data and volatility ML
quantlab/market.py           Yahoo Finance historical data interface
tests/                       Model, statistical and dashboard tests
docs/                        Technical documentation and limitations
.github/workflows/tests.yml  Automated CI
.streamlit/config.toml       Theme
```

## Deployment

The app is compatible with Streamlit Community Cloud. Select this repository,
branch `main`, main file `app.py`, and deploy. Publishing to a host is a
separate action and must not be inferred from passing CI tests.

## Important limitations

This is a research and education project, not trading infrastructure.
No broker connection or transaction execution is supported. In sample
optimisation can overfit. Past asset returns are not a forecast. The equal
weight comparison is gross of costs while the minimum variance strategy is
net of assumed costs. The Gaussian risk benchmark imposes an often unrealistic
distributional assumption. The volatility model uses a single chronological
holdout rather than nested tuning. Results depend on data quality and
should not be interpreted as evidence of future profits.

## Maintainer

Independent MSc level mathematical finance research project.
