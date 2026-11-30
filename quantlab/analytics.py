"""Portfolio analytics with explicit daily return conventions."""
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

TRADING_DAYS = 252


def validate_returns(returns, minimum=60):
    frame = pd.DataFrame(returns).copy()
    if frame.ndim != 2 or len(frame) < minimum or frame.shape[1] < 1 or frame.shape[1] > 12:
        raise ValueError(f"Expected at least {minimum} observations and 1 to 12 assets")
    try:
        values = frame.to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Returns must contain numeric values") from exc
    if not np.isfinite(values).all() or np.any(values <= -1):
        raise ValueError("Daily decimal returns must be finite and strictly greater than -1")
    frame = pd.DataFrame(values, index=frame.index, columns=frame.columns)
    return frame


def wealth_curve(returns, initial=1.0):
    x = pd.Series(returns, dtype=float)
    if x.empty or not np.isfinite(x).all() or (x <= -1).any() or initial <= 0:
        raise ValueError("Invalid daily returns or initial wealth")
    return initial * (1.0 + x).cumprod()


def drawdown_series(returns):
    w = wealth_curve(returns)
    running_max = w.cummax().clip(lower=1.0)
    return w / running_max - 1.0


def summary_statistics(returns, annual_risk_free=0.04):
    frame = validate_returns(returns, minimum=3)
    if not np.isfinite(annual_risk_free):
        raise ValueError("Invalid risk free rate")
    total = (1 + frame).prod() - 1
    annual_return = (1 + total) ** (TRADING_DAYS / len(frame)) - 1
    vol = frame.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (frame.mean() * TRADING_DAYS - annual_risk_free) / vol.replace(0, np.nan)
    max_dd = pd.Series({col: drawdown_series(frame[col]).min() for col in frame})
    return pd.DataFrame({"Total return": total, "Annualised return": annual_return,
                         "Annualised volatility": vol, "Sharpe": sharpe,
                         "Maximum drawdown": max_dd})


def historical_risk(losses, confidence=0.95):
    x = np.asarray(losses, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not 0 < confidence < 1:
        raise ValueError("Invalid losses or confidence")
    from quantlab.core import expected_shortfall
    return float(np.quantile(x, confidence)), expected_shortfall(x, confidence)


def gaussian_risk(returns, confidence=0.95, portfolio_value=1.0):
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not 0 < confidence < 1 or portfolio_value <= 0:
        raise ValueError("Invalid daily returns, confidence or portfolio value")
    avg = x.mean()
    vol = x.std(ddof=1)
    z = norm.ppf(confidence)
    var = portfolio_value * (-avg + z * vol)
    es = portfolio_value * (-avg + vol * norm.pdf(z) / (1 - confidence))
    return float(var), float(es)


def kupiec_test(exceptions, confidence=0.95):
    """Unconditional coverage likelihood ratio test, with edge cases handled."""
    e = np.asarray(exceptions)
    if e.ndim != 1 or e.size == 0 or not np.isin(e, [False, True, 0, 1]).all():
        raise ValueError("Exceptions must be a nonempty Boolean vector")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be in (0, 1)")
    n = e.size
    k = int(e.sum())
    p0 = 1.0 - confidence
    phat = k / n
    null_ll = k * np.log(p0) + (n - k) * np.log1p(-p0)
    alt_ll = (k * np.log(phat) if k else 0.0) + ((n-k) * np.log1p(-phat) if k < n else 0.0)
    statistic = max(0.0, 2 * (alt_ll - null_ll))
    return {"observations": int(n), "exceptions": k, "exception_rate": phat,
            "expected_rate": p0, "lr_statistic": statistic, "p_value": float(chi2.sf(statistic, 1))}


def historical_var_backtest(returns, window=252, confidence=.95):
    """One step ahead rolling VaR. Forecast for t only uses observations before t."""
    x = pd.Series(returns, dtype=float)
    if len(x) <= window or window < 30 or not np.isfinite(x).all() or (x <= -1).any():
        raise ValueError("Provide more observations than the historical risk window")
    losses = -x.to_numpy()
    predicted = np.array([np.quantile(losses[t-window:t], confidence)
                          for t in range(window, len(x))])
    realised = losses[window:]
    result = pd.DataFrame({"Realised loss": realised, "VaR forecast": predicted,
                           "Exception": realised > predicted}, index=x.index[window:])
    return result, kupiec_test(result["Exception"].to_numpy(), confidence)
