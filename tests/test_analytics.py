import numpy as np
import pandas as pd
import pytest
from quantlab.analytics import (validate_returns, wealth_curve, drawdown_series,
    summary_statistics, historical_risk, gaussian_risk, kupiec_test, historical_var_backtest)
from quantlab.backtest import min_variance_weights, walk_forward_backtest
from quantlab.research import synthetic_returns


def test_wealth_and_drawdown():
    x = pd.Series([.1, -.2, .1])
    assert np.isclose(wealth_curve(x).iloc[-1], .968)
    assert np.isclose(drawdown_series(x).min(), -.2)


def test_stats():
    x = synthetic_returns(300)
    result = summary_statistics(x)
    assert list(result.columns) == ["Total return", "Annualised return", "Annualised volatility", "Sharpe", "Maximum drawdown"]
    assert (result["Maximum drawdown"] <= 0).all()


def test_invalid_returns():
    with pytest.raises(ValueError):
        validate_returns(pd.DataFrame({"a": [0.01, -1.0, 0.02]}), minimum=3)


def test_risk_statistics():
    var, es = historical_risk([1, 2, 3, 4], .5)
    assert var == 2.5 and es == 3.5
    gvar, ges = gaussian_risk([-.1, 0.0, .1, 0.0])
    assert ges >= gvar


def test_kupiec_boundaries():
    for seq in ([0] * 40, [1] * 40, [0, 1] * 20):
        result = kupiec_test(seq)
        assert np.isfinite(result["p_value"])
        assert 0 <= result["p_value"] <= 1


def test_risk_backtest_has_no_future_leakage():
    data = synthetic_returns(370)["Asset A"]
    original, _ = historical_var_backtest(data, window=90)
    shifted = data.copy()
    shifted.iloc[-1] = .9
    modified, _ = historical_var_backtest(shifted, window=90)
    np.testing.assert_allclose(original["VaR forecast"], modified["VaR forecast"])


def test_min_variance_constraints():
    r = synthetic_returns(300)
    w = min_variance_weights(r)
    assert np.isclose(w.sum(), 1)
    assert (w >= 0).all()


def test_walk_forward_reproducible_and_costs():
    r = synthetic_returns(330)
    result, trades = walk_forward_backtest(r, lookback=100, rebalance=21, cost_bps=10)
    result2, trades2 = walk_forward_backtest(r, lookback=100, rebalance=21, cost_bps=10)
    pd.testing.assert_frame_equal(result, result2)
    pd.testing.assert_frame_equal(trades, trades2)
    assert len(result) == 230
    assert (trades["Trade cost"] >= 0).all()
    no_fee, _ = walk_forward_backtest(r, lookback=100, rebalance=21, cost_bps=0)
    assert result["Minimum variance, net"].iloc[-1] <= no_fee["Minimum variance, net"].iloc[-1] + 1e-10
