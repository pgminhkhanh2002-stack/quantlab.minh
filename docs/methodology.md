# Mathematical methodology

## European call valuation
Black–Scholes assumes constant risk-free rate, constant volatility and no dividends. Its closed-form European call price is a benchmark for numerical approaches.

### Monte Carlo
Generate lognormal terminal prices under risk-neutral drift r, discount European option payoffs and report sampling standard error. With independent paths, Monte Carlo estimation error is proportional to 1/sqrt(n) asymptotically.

### Finite difference
Implicit backward Euler discretisation on a truncated spot-price domain solves the Black–Scholes equation. The far-field call boundary is approximated by S_max - K exp(-r tau). This has discretisation error depending on the spot and time grids.

## Market risk
GBM scenario losses are based on an explicitly assumed physical drift. Empirical VaR is the selected loss quantile; expected shortfall averages the upper loss tail with fractional mass adjustment. It is not a calibrated real-world risk forecast.

## Portfolio
Daily simple returns are annualised with 252 trading days. The constrained optimiser maximises in-sample Sharpe ratio, long-only with weights summing to 1. Random portfolios illustrate the feasible region, not an exact efficient frontier.

## Machine learning
Predict the following 21 trading-day realised volatility from trailing 5, 10, 21 and 63-day volatilities. Use chronological train/test split with a 21-observation purge; compare random forest against 21-day rolling-volatility baseline on MAE and RMSE. The example is educational and should not be used to predict actual trading outcomes without careful further validation.

## Historical data
Yahoo Finance historical auto-adjusted close prices are optional. Data are downloaded per ticker, joined on common trading dates and transformed to simple daily returns. These prices are not an authenticated real-time feed.
