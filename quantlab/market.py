"""Optional public Yahoo Finance historical market data (no API key)."""
import pandas as pd
import numpy as np

def yahoo_returns(tickers, period='5y'):
    """Return daily decimal close-to-close returns with a shared date index.

    Prices may be unavailable, delayed or adjusted by the provider.
    The function does not impute missing prices.
    """
    import yfinance as yf
    names = list(dict.fromkeys(x.strip().upper() for x in tickers if x.strip()))
    if len(names) < 2 or len(names) > 8:
        raise ValueError('Select between 2 and 8 unique tickers.')
    prices = {}
    for symbol in names:
        raw = yf.download(symbol, period=period, auto_adjust=True, progress=False, threads=False)
        if raw.empty:
            raise ValueError(f'No Yahoo Finance prices available for {symbol}.')
        close = raw['Close']
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        prices[symbol] = pd.to_numeric(close, errors='coerce')
    frame = pd.DataFrame(prices).dropna(how='any')
    if len(frame) < 220 or not np.isfinite(frame.to_numpy()).all() or (frame <= 0).any().any():
        raise ValueError('Not enough clean overlapping historical prices (need 220+).')
    out = frame.pct_change(fill_method=None).dropna()
    if len(out) < 200:
        raise ValueError('Need at least 200 overlapping trading-day returns.')
    return out
