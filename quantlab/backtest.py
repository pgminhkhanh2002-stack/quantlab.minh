"""Out of sample portfolio backtesting with explicit timing and trading costs."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from quantlab.analytics import validate_returns


def min_variance_weights(train, ridge=1e-6):
    frame = validate_returns(train, minimum=60)
    covariance = frame.cov().to_numpy() * 252 + ridge * np.eye(frame.shape[1])
    n = len(covariance)
    result = minimize(lambda w: float(w @ covariance @ w), np.ones(n) / n,
                      method="SLSQP", bounds=[(0, 1)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
                      options={"ftol": 1e-11, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Optimiser failed: {result.message}")
    weights = np.maximum(0, result.x)
    return weights / weights.sum()


def walk_forward_backtest(returns, lookback=252, rebalance=21, cost_bps=10):
    """Train strictly before each test block; rebalance at block open.

    Each rebalance sets target weights based on trailing data only. Turnover
    is the L1 weight change and cost is applied to portfolio wealth.
    Within a block, weights drift with cumulative simple asset returns.
    """
    frame = validate_returns(returns, minimum=100)
    n, m = frame.shape
    if m < 2 or lookback < 60 or lookback >= n or rebalance < 1 or not 0 <= cost_bps <= 1000:
        raise ValueError("Invalid lookback, rebalance interval or transaction costs")
    asset_returns = frame.to_numpy()
    rolling = []
    equal = []
    dates = []
    previous_weights = np.zeros(m)
    wealth = 1.0
    equal_wealth = 1.0
    records = []
    for start in range(lookback, n, rebalance):
        target = min_variance_weights(frame.iloc[start-lookback:start])
        turnover = float(np.abs(target - previous_weights).sum())
        cost_fraction = turnover * cost_bps / 10000
        wealth *= 1 - cost_fraction
        # Equal weight comparator rebalances with the same cadence, without costs.
        equal_weights = np.ones(m) / m
        for t in range(start, min(start + rebalance, n)):
            asset_day = asset_returns[t]
            gross = float(target @ asset_day)
            equal_day = float(equal_weights @ asset_day)
            wealth *= 1 + gross
            equal_wealth *= 1 + equal_day
            rolling.append(wealth)
            equal.append(equal_wealth)
            dates.append(frame.index[t])
            target = target * (1 + asset_day) / (1 + gross)
            equal_weights = equal_weights * (1 + asset_day) / (1 + equal_day)
        previous_weights = target
        records.append({"Date": frame.index[start], "Turnover": turnover, "Trade cost": cost_fraction,
                        **{str(c): float(v) for c, v in zip(frame.columns, min_variance_weights(frame.iloc[start-lookback:start]))}})
    wealth_frame = pd.DataFrame({"Minimum variance, net": rolling,
                                 "Equal weight, gross": equal}, index=dates)
    return wealth_frame, pd.DataFrame(records).set_index("Date")
