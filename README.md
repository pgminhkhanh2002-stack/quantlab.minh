# QuantLab - Quantitative Finance Research Terminal

[![QuantLab CI](https://github.com/pgminhkhanh2002-stack/quantlab.minh/actions/workflows/tests.yml/badge.svg)](https://github.com/pgminhkhanh2002-stack/quantlab.minh/actions/workflows/tests.yml)

An educational quantitative finance dashboard developed in Python. It connects stochastic modelling, European derivatives pricing, numerical methods, financial risk, portfolio optimisation and time series machine learning.

## Features
- **Derivatives:** Black-Scholes call and put, Monte Carlo confidence interval, implicit Euler finite-difference solver, pricing-error experiment.
- **Market risk:** seeded GBM paths, simulated VaR and expected shortfall, CSV download.
- **Portfolio:** long only constrained max-Sharpe solution, random feasible portfolio scatter plot and cumulative returns.
- **ML research:** 21-trading-day realised volatility prediction, random forest vs rolling-volatility baseline, chronological test and predictions export.
- **Data:** seeded synthetic multi-asset returns, user-uploaded CSV of daily decimal returns, or Yahoo Finance historical prices.

## Quick start
Python 3.11 or 3.12 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

The dashboard should open at http://localhost:8501.

## Historical data
Select **Yahoo Finance history** in the sidebar and enter 2-8 comma-separated ticker symbols. Default example: AAPL, MSFT, GOOGL. The program downloads roughly five years of historical auto-adjusted daily closing prices and computes common date daily simple returns. This needs network access and provider availability. **It is not a live-price or trading execution system.** Use uploaded returns CSV if needed. The default synthetic mode works without external market data.

## Repository architecture
- `app.py` - Streamlit research dashboard
- `quantlab/core.py` - pricing, simulation, risk and optimisation
- `quantlab/research.py` - synthetic returns and volatility ML
- `quantlab/market.py` - optional historical price source
- `benchmark.py` - reproducible pricing comparison
- `tests/` - unit tests
- `.github/workflows/tests.yml` - GitHub Actions CI
- `docs/` - methodology and benchmark
- `.streamlit/config.toml` - dark theme

## Deployment
Deploy on Streamlit Community Cloud or a compatible Python hosting platform with entry point `app.py` and `requirements.txt`. Deployment is **not** included in repository creation and requires the hosting account to be configured.

## Limitations and disclaimer
Educational research only. Pricing uses constant parameters and assumes no dividends. Risk scenarios depend on an assumed physical drift, rather than a fitted forecast. Portfolio and machine-learning results are not proof of out of sample financial performance. Yahoo historical data may be delayed, revised or unavailable. No trade execution or investment advice is provided.

See [methodology](docs/methodology.md) and [benchmark](docs/benchmark.md).
