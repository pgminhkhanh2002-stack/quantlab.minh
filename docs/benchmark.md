# Reproducible benchmark

Run:

```bash
python benchmark.py
python -m pytest -q
```

For pricing comparisons the example parameters are spot=100, strike=100, maturity=1 year, volatility=20%, annual risk-free rate=4%, and random seed=42. Monte Carlo uses 50,000 independent paths; the finite difference approximation uses 300 space and 300 time steps.

Black–Scholes is an analytical benchmark. Numerical results depend on the discretisation, random seed, dependency versions, and computing environment. Never interpret simulated prices as market quotes.

The automated tests cover put-call parity, finite-difference accuracy, Monte Carlo sampling uncertainty, positive simulated prices, expected shortfall, portfolio weights and ML output validity.
