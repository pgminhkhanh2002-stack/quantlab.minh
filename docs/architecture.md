# System architecture

```text
User controls
    |
    v
Streamlit application (app.py)
    |                  |                  |
    v                  v                  v
Data layer         Numerical layer     Research layer
market.py          core.py             research.py
synthetic_returns  analytics.py        forward volatility
CSV importer       backtest.py         evaluation
    |                  |                  |
    +------------------+------------------+
                       |
                Plotly reports
                       |
            CSV exports and transparent notes
```

## Research design

The same return panel feeds the overview, portfolio, walk forward backtest
and volatility experiment. Derivative pricing and GBM scenarios have their own
parameters so the dashboard does not confuse risk neutral price dynamics
with physical market return assumptions.

All random experiments use an explicit seed. A numerical result is labelled
as a simulation or as historical evidence according to the source.
The portfolio walk forward uses past samples exclusively and applies
transaction costs at rebalance. The VaR evaluation also uses a strictly
lagged forecast window.

## Quality gates

GitHub Actions installs dependencies on Python 3.12, compiles Python files,
executes mathematical unit tests and runs the Streamlit smoke test.
Passing tests do not guarantee successful public hosting or data provider uptime.
