# QuantLab research methodology

## Scope and purpose
QuantLab provides transparent educational numerical experiments. The data source
is identified explicitly, and the calculations below describe the units used.

## Analytical derivatives and simulation
A European call without dividends has analytical value

`C = S Phi(d1) - K exp(-r T) Phi(d2)`, where

`d1 = [ln(S/K) + (r + 0.5 sigma^2)T] / (sigma sqrt(T))`,
`d2 = d1 - sigma sqrt(T)`.

The risk neutral GBM is `dS = r S dt + sigma S dW`.
The terminal price is simulated exactly using independent Gaussian shocks.
The call estimator averages discounted terminal payoffs and reports a normal
approximation sampling interval. Its Monte Carlo sampling error scales as
`1/sqrt(number of paths)` asymptotically.

The finite difference solver discretises the Black Scholes PDE with implicit
Euler on a truncated price interval, with an asymptotic upper call boundary.
Its approximation depends on spot and time grid resolution.

## Market risk
Daily historical losses are negative daily simple returns.
Empirical VaR is a sample quantile, and expected shortfall is the weighted
average of the largest `1 - confidence` fraction of losses, including the
fractional order statistic at the tail boundary.

For daily Gaussian returns with sample mean m and sample standard deviation s,
one day loss VaR is `-m + s Phi^{-1}(confidence)`.
The Gaussian ES is `-m + s phi(z)/(1-confidence)`.
Both statistics are losses relative to current portfolio value.

Historical VaR backtesting uses the preceding 252 returns to forecast the next
one day loss quantile. Kupiec's likelihood ratio test considers unconditional
exception frequency under a Bernoulli model. Its p value is not proof that
exceptions are independent or that the model is suitable for capital regulation.

## Portfolio allocation
The maximum Sharpe portfolio uses annualised arithmetic mean returns,
sample covariance, 252 trading days, long only weights and full investment.
The optimisation is in sample and is sensitive to estimation error.

The walk forward minimum variance portfolio is fitted on trailing observations.
Weights are rebalanced at the start of each future block, with linear costs
equal to turnover times the selected basis points. Allocations drift with
returns between scheduled rebalances. The equal weight benchmark is shown
gross of costs, so the comparison is not cost equivalent.

## Volatility ML
The target is the realised standard deviation of the subsequent 21 returns,
annualised. Features include past 5, 10, 21 and 63 day volatilities.
The experiment uses a chronological 80 percent split with a 21 day purge,
and compares a fixed configuration random forest against a trailing 21 day
volatility baseline. Overlapping targets and nonstationarity limit inference.

## Data quality, limitations and reproducibility
The default data generator is intentionally synthetic and regime varying.
Historical Yahoo Finance prices are adjusted and not real time. Uploaded CSV
must contain decimal daily returns. No missing value imputation is performed.
Calendar handling, index composition and corporate actions are dependencies
of the upstream data source. No claim of predictive profitability is made.
