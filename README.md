# QuantLab
An educational quantitative finance engine for European option valuation and market risk simulation.

## Quick start
Python 3.11 recommended.
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
streamlit run app.py
```
## Mathematical methodology
Geometric Brownian motion: dS = mu S dt + sigma S dW. Exact lognormal increments are simulated with a seeded NumPy generator. Under the risk-neutral measure, drift equals the risk-free rate; European call valuation uses discounted terminal payoff and reports a normal-approximation Monte Carlo confidence interval. Black–Scholes provides an analytical benchmark. Under the physical measure, a separately specified drift is used to estimate terminal loss, empirical 95% VaR and tail-mean expected shortfall.

## Architecture
- `quant.py`: pricing, simulation and risk functions
- `app.py`: interactive Streamlit interface
- `tests/`: reproducibility, put-call parity and risk tests
- `.github/workflows/tests.yml`: automated tests on push and pull request

## Research roadmap (not implemented)
1. Compare Monte Carlo error across sample sizes and seeds; verify N^(-1/2) convergence.
2. Implement finite-difference Black–Scholes PDE solver and grid convergence tests.
3. Calibrate volatility using historical returns and compare GBM with GARCH.
4. Evaluate out-of-sample risk forecasts using chronological splits and VaR backtesting.
5. Add portfolio covariance, constrained optimization and transaction costs.
6. Compare machine learning volatility models with simple statistical baselines; avoid look-ahead bias.

## Limitations
Constant volatility and rates, no dividends, no transaction costs, single asset, simulated data. Physical drift is assumed rather than estimated. Not financial advice. No claim of predictive performance.
