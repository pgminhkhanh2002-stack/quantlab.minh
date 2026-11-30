# Validation and scope

The CI pipeline checks numerical identity and approximation, simulation
reproducibility, risk edge cases, portfolio constraints, walk forward leakage
properties and Streamlit application startup.

## What the test suite establishes

- Option pricing: analytical put call parity and numerical agreement.
- Risk: finite input validation, finite VaR and ES, coverage calculation.
- Portfolio: nonnegative allocations, full investment, stable deterministic data.
- Chronology: historical VaR never uses the return for the forecast date.
- Walk forward: training ends before evaluation; transaction costs reduce wealth.
- UI smoke test: default seven tab application script runs without exceptions.

## What it does not establish

- Market data provider uptime, rate limits, licensing or corporate action accuracy.
- Economic or statistical significance of alpha or volatility model improvements.
- Correct handling of every possible user uploaded CSV.
- Performance under high concurrency, malicious inputs or infrastructure failure.
- Public deployment, custom domain, production security or regulatory suitability.

Before portfolio publication, independently check the public application and
include the stable deployment URL only after it exists.
