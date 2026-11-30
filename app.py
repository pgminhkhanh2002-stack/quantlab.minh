"""QuantLab | Employer facing quantitative finance research dashboard."""
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from quantlab.core import (
    black_scholes, simulate, monte_carlo, finite_difference, portfolio,
    expected_shortfall,
)
from quantlab.research import synthetic_returns, forecast
from quantlab.market import yahoo_returns
from quantlab.analytics import (
    summary_statistics, drawdown_series, historical_risk, gaussian_risk,
    historical_var_backtest,
)
from quantlab.backtest import walk_forward_backtest

st.set_page_config(
    page_title="QuantLab | Quantitative Research",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp {background-color: #0b1220;}
    [data-testid="stMetric"] {
        padding: 14px 17px; background: #142136; border-radius: 12px;
        border: 1px solid #263b56;
    }
    [data-testid="stMetricLabel"] {color:#a9bdd6;}
    h1,h2,h3 {letter-spacing:-.02em;}
    .ql-caption {color:#91a6c0;font-size:0.89rem;}
    .ql-hero {padding: 22px 24px; background:linear-gradient(112deg,#172e49,#101a2a);
              border-radius:14px;border:1px solid #284866;margin-bottom:20px;}
    .ql-kicker {font-size:.75rem;letter-spacing:.13em;color:#50d6af;font-weight:700;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="ql-hero">
      <div class="ql-kicker">QUANTITATIVE RESEARCH TERMINAL</div>
      <h1 style="margin:.35rem 0 .5rem">QuantLab</h1>
      <p class="ql-caption" style="margin:0">Transparent models. Reproducible experiments.
      Explicit assumptions. Python research and financial engineering.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Independent educational research | No investment recommendations or execution")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_history(symbols, period):
    return yahoo_returns(symbols, period=period)


@st.cache_data(show_spinner=False)
def generate_synthetic(seed):
    return synthetic_returns(n=1500, seed=int(seed))


@st.cache_data(show_spinner=False)
def pricing_experiment(spot, strike, maturity, rate, volatility, seed):
    analytic_call, analytic_put = black_scholes(spot, strike, maturity, rate, volatility)
    mc, se = monte_carlo(spot, strike, maturity, rate, volatility, n=50000, seed=int(seed))
    pde = finite_difference(spot, strike, maturity, rate, volatility)
    return analytic_call, analytic_put, mc, se, pde


with st.sidebar:
    st.header("Research controls")
    source = st.radio("Data source", ["Synthetic experiment", "Yahoo Finance history", "Upload returns CSV"])
    tickers = ""
    period = "5y"
    upload = None
    if source == "Yahoo Finance history":
        tickers = st.text_input("Ticker symbols", "AAPL, MSFT, GOOGL")
        period = st.selectbox("Historical period", ["2y", "5y", "10y"], index=1)
    if source == "Upload returns CSV":
        upload = st.file_uploader("Daily decimal returns CSV", type="csv")
    seed = st.number_input("Simulation seed", min_value=0, max_value=999999, value=42)
    st.divider()
    st.subheader("Pricing assumptions")
    s = st.number_input("Spot price", min_value=1.0, max_value=100000.0, value=100.0)
    k = st.number_input("Strike price", min_value=1.0, max_value=100000.0, value=100.0)
    t = st.slider("Maturity in years", 0.1, 3.0, 1.0, 0.1)
    sigma = st.slider("Annual volatility", 0.05, 0.80, 0.20, 0.01)
    r = st.slider("Risk free rate", -0.05, 0.15, 0.04, 0.005)
    mu = st.slider("Assumed physical drift", -0.20, 0.30, 0.08, 0.01)


if source == "Synthetic experiment":
    returns = generate_synthetic(int(seed))
    data_note = "Seeded synthetic daily returns. These are not historical market observations."
elif source == "Yahoo Finance history":
    try:
        returns = fetch_history(tuple(tickers.split(",")), period)
    except Exception as exc:
        st.error(f"Could not load historical prices: {exc}")
        st.stop()
    data_note = "Historical auto adjusted Yahoo Finance closing prices. Not a real time feed."
else:
    if upload is None:
        st.info("Upload a CSV containing at least 200 days and 2 to 8 numeric asset return columns.")
        st.stop()
    try:
        raw = pd.read_csv(upload)
        # Optional date column is preserved as the index.
        dates = None
        for name in ("Date", "date"):
            if name in raw.columns:
                dates = pd.to_datetime(raw.pop(name), errors="raise")
                break
        if raw.shape[1] < 2 or raw.shape[1] > 8:
            raise ValueError("Provide between 2 and 8 asset return columns")
        returns = raw.apply(pd.to_numeric, errors="raise")
        if len(returns) < 200 or returns.isna().any().any():
            raise ValueError("At least 200 complete daily rows are required")
        if (returns <= -1).any().any() or not np.isfinite(returns.to_numpy()).all():
            raise ValueError("Returns must be finite decimal values greater than -1")
        if dates is not None:
            if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
                raise ValueError("Dates must be valid, unique and increasing")
            returns.index = pd.DatetimeIndex(dates)
    except Exception as exc:
        st.error(f"Invalid uploaded CSV: {exc}")
        st.stop()
    data_note = "User supplied daily decimal returns. Validate data provenance before interpreting results."

st.info(data_note)
st.caption(
    f"Sample: {len(returns):,} trading days | "
    f"Assets: {', '.join(str(x) for x in returns.columns)} | "
    f"Frequency: daily simple returns"
)

tabs = st.tabs([
    "Overview", "Derivatives", "Market risk", "Portfolio",
    "Walk forward", "Volatility ML", "Data and methodology",
])

with tabs[0]:
    st.subheader("Research overview")
    stats = summary_statistics(returns, annual_risk_free=r)
    cols = st.columns(4)
    cols[0].metric("Assets", len(returns.columns))
    cols[1].metric("Daily observations", f"{len(returns):,}")
    cols[2].metric("Mean annual volatility", f"{stats['Annualised volatility'].mean():.1%}")
    cols[3].metric("Worst drawdown", f"{stats['Maximum drawdown'].min():.1%}")
    st.markdown("#### Growth of one unit invested")
    equity = (1 + returns).cumprod()
    st.plotly_chart(px.line(equity, labels={"index": "Date", "value": "Wealth index", "variable": "Asset"}),
                    use_container_width=True)
    st.markdown("#### Asset diagnostics")
    st.dataframe(stats.style.format({
        "Total return": "{:.2%}", "Annualised return": "{:.2%}",
        "Annualised volatility": "{:.2%}", "Sharpe": "{:.2f}",
        "Maximum drawdown": "{:.2%}"}), use_container_width=True)
    st.caption("Performance shown for the selected data source, without trading costs.")

with tabs[1]:
    st.subheader("European option pricing")
    analytic_call, analytic_put, mc, se, pde = pricing_experiment(s, k, t, r, sigma, seed)
    cols = st.columns(4)
    for col, title, val in zip(cols,
                                ["Black Scholes call", "Black Scholes put", "Monte Carlo call", "Implicit PDE call"],
                                [analytic_call, analytic_put, mc, pde]):
        col.metric(title, f"{val:.4f}")
    st.caption(f"Monte Carlo 95% confidence interval: {mc-1.96*se:.4f} to {mc+1.96*se:.4f}")
    comparison = pd.DataFrame({
        "Method": ["Black Scholes analytical", "Monte Carlo simulation", "Implicit finite difference"],
        "Call price": [analytic_call, mc, pde],
        "Absolute error": [0, abs(mc-analytic_call), abs(pde-analytic_call)],
    })
    left, right = st.columns([1, 1])
    with left:
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.caption("Monte Carlo uses 50,000 terminal scenarios. The PDE uses an implicit Euler grid.")
    with right:
        spots = np.linspace(max(1, s * .4), s * 1.8, 65)
        values = [black_scholes(float(x), k, t, r, sigma)[0] for x in spots]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=spots, y=values, mode="lines", name="European call"))
        fig.add_vline(x=s, line_dash="dot")
        fig.update_layout(title="Call value versus spot", xaxis_title="Spot price",
                          yaxis_title="Option value", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Monte Carlo convergence")
    rows = []
    for count in (1000, 3000, 10000, 50000):
        val, stderr = monte_carlo(s, k, t, r, sigma, n=count, seed=int(seed))
        rows.append({"Paths": count, "Estimate": val, "Absolute error": abs(val-analytic_call),
                     "Standard error": stderr})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Stochastic estimates fluctuate with the seed. Lower error in a single run is not guaranteed.")

with tabs[2]:
    st.subheader("Loss distribution and model validation")
    confidence = st.slider("Risk confidence level", .90, .99, .95, .01)
    asset = st.selectbox("Asset for empirical risk", returns.columns, key="risk_asset")
    observed_losses = -returns[asset].to_numpy()
    hist_var, hist_es = historical_risk(observed_losses, confidence)
    gauss_var, gauss_es = gaussian_risk(returns[asset].to_numpy(), confidence)
    cols = st.columns(4)
    for col, title, number in zip(cols, ["Historical VaR", "Historical ES", "Gaussian VaR", "Gaussian ES"],
                                   [hist_var, hist_es, gauss_var, gauss_es]):
        col.metric(title, f"{number:.2%}")
    st.caption("One trading day loss fractions. Gaussian risk assumes normally distributed simple returns.")
    fig = px.histogram(pd.DataFrame({"Daily loss": observed_losses}), x="Daily loss", nbins=55,
                       title="Observed daily loss distribution")
    fig.add_vline(x=hist_var, line_color="#f59e0b", line_dash="dash")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Out of sample historical VaR backtest")
    if len(returns) > 252:
        backtest_frame, validation = historical_var_backtest(returns[asset], window=252, confidence=confidence)
        left, right, other = st.columns(3)
        left.metric("Forecast days", validation["observations"])
        right.metric("Observed exceptions", validation["exceptions"])
        other.metric("Kupiec p value", f"{validation['p_value']:.3f}")
        st.line_chart(backtest_frame[["Realised loss", "VaR forecast"]])
        st.caption("Each VaR forecast uses only the previous 252 observations. A p value is not proof of model adequacy.")
    else:
        st.info("Historical VaR validation needs more than 252 observations.")
    st.markdown("#### GBM scenario analysis")
    paths = simulate(s, mu, sigma, t, steps=100, paths=1200, seed=int(seed))
    simulated_losses = s - paths[-1]
    loss_var, loss_es = historical_risk(simulated_losses, confidence)
    x, y = st.columns(2)
    x.metric("Scenario VaR per unit", f"{loss_var:.2f}")
    y.metric("Scenario ES per unit", f"{loss_es:.2f}")
    st.line_chart(pd.DataFrame(paths[:, :24]))
    st.download_button("Export scenario losses", pd.DataFrame({"Loss": simulated_losses}).to_csv(index=False),
                       "quantlab_scenario_losses.csv", mime="text/csv")
    st.caption("Physical measure GBM losses use an assumed drift, not a fitted market forecast.")

with tabs[3]:
    st.subheader("Long only portfolio optimisation")
    weights, (annual_return, vol, sharpe), means, covariance = portfolio(returns, r)
    cols = st.columns(3)
    cols[0].metric("Annual expected return", f"{annual_return:.2%}")
    cols[1].metric("Annual volatility", f"{vol:.2%}")
    cols[2].metric("In sample Sharpe", f"{sharpe:.2f}")
    wc = pd.DataFrame({"Asset": returns.columns, "Weight": weights})
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.bar(wc, x="Asset", y="Weight", title="Optimal portfolio weights"),
                        use_container_width=True)
        st.dataframe(wc.style.format({"Weight": "{:.2%}"}), use_container_width=True, hide_index=True)
    with right:
        st.plotly_chart(px.imshow(returns.corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                                 zmin=-1, zmax=1, title="Correlation matrix"), use_container_width=True)
    rng = np.random.default_rng(int(seed))
    samples = rng.dirichlet(np.ones(len(weights)), size=1500)
    cloud = pd.DataFrame({"Volatility": np.sqrt(np.einsum("ij,jk,ik->i", samples, covariance, samples)),
                          "Expected return": samples @ means})
    st.plotly_chart(px.scatter(cloud, x="Volatility", y="Expected return",
                               title="Feasible random portfolios"), use_container_width=True)
    st.caption("In sample Sharpe maximisation is sensitive to estimates. The random cloud is not the exact efficient frontier.")

with tabs[4]:
    st.subheader("Historical walk forward evaluation")
    lookback = st.slider("Training window in days", 90, min(500, len(returns)-1), min(252, len(returns)-1), 1)
    rebalance = st.slider("Rebalance every N trading days", 5, 63, 21, 1)
    cost_bps = st.slider("One way transaction cost in basis points", 0, 100, 10, 1)
    wealth, trades = walk_forward_backtest(returns, lookback=lookback,
                                          rebalance=rebalance, cost_bps=cost_bps)
    columns = st.columns(3)
    columns[0].metric("Minimum variance, net", f"{wealth.iloc[-1,0]-1:+.1%}")
    columns[1].metric("Equal weight, gross", f"{wealth.iloc[-1,1]-1:+.1%}")
    columns[2].metric("Total turnover", f"{trades['Turnover'].sum():.2f}x")
    st.plotly_chart(px.line(wealth, labels={"index": "Date", "value": "Wealth index",
                                            "variable": "Strategy"}, title="Out of sample equity curves"),
                    use_container_width=True)
    st.dataframe(trades.tail(15), use_container_width=True)
    st.download_button("Export rebalance audit trail", trades.to_csv(), "quantlab_rebalances.csv",
                       mime="text/csv")
    st.caption("Each training window ends before the first test day. Minimum variance is net of assumed linear turnover costs.")
    st.caption("The equal weight comparator is gross of costs and is not directly cost comparable.")

with tabs[5]:
    st.subheader("Forward realised volatility research")
    asset = st.selectbox("Volatility asset", returns.columns, key="ml_asset")
    predictions, metrics = forecast(returns[asset])
    cols = st.columns(2)
    cols[0].metric("Random forest RMSE", f"{metrics.loc['Random forest','RMSE']:.4f}")
    cols[1].metric("Rolling baseline RMSE", f"{metrics.loc['Rolling baseline','RMSE']:.4f}")
    st.plotly_chart(px.line(predictions, title="Chronological test set",
                            labels={"value": "Annualised volatility", "variable": "Series"}),
                    use_container_width=True)
    st.dataframe(metrics, use_container_width=True)
    st.download_button("Export volatility predictions", predictions.to_csv(),
                       "quantlab_volatility_predictions.csv", mime="text/csv")
    st.caption("Target is realised volatility over the next 21 days. Training and test periods are separated by a 21 day purge.")
    st.caption("Model selection and overlapping forecast horizons limit the strength of statistical conclusions.")

with tabs[6]:
    st.subheader("Data provenance and research controls")
    st.write(data_note)
    st.dataframe(returns.head(20), use_container_width=True)
    st.download_button("Download daily returns", returns.to_csv(), "quantlab_daily_returns.csv",
                       mime="text/csv")
    st.markdown("""
### Model assumptions
- Option pricing uses constant volatility and rates, European exercise and no dividends.
- GBM scenarios use an assumed physical drift. Derivative valuation uses the risk neutral drift.
- Portfolio estimates use historical means and covariance, annualised at 252 trading days.
- The walk forward strategy has a training window, rebalancing schedule and explicit costs.
- The VaR backtest measures unconditional exception frequency. It does not test independence.
- Volatility forecasting uses a chronological split and compares against a simple baseline.
- Historical data from external providers can contain gaps, revisions and survivorship bias.

### Reproducibility
The repository includes deterministic simulation seeds, documented methods,
unit tests, a Streamlit smoke test and GitHub Actions CI.

### Limitations
This is a research prototype. It is not calibrated for order execution, regulatory
capital assessment, investment advice or production risk management.
""")
    st.link_button("Source code and technical notes",
                   "https://github.com/pgminhkhanh2002-stack/quantlab.minh")

st.divider()
st.caption("QuantLab | Independent quantitative finance research project | Transparent limitations, reproducible code")
