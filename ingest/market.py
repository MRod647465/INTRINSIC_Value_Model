"""Market data: Alpha Vantage prices and FRED rates. Keys come from environment variables
(set as GitHub Actions secrets in the workflow)."""

from __future__ import annotations

import os
from datetime import datetime

import requests

AV_URL = "https://www.alphavantage.co/query"
FRED_URL = "https://api.stlouisfed.org/fred/series/observations"


def _av_key() -> str:
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        raise RuntimeError("ALPHAVANTAGE_API_KEY is not set")
    return key


def _fred_key() -> str:
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY is not set")
    return key


def daily_adjusted_closes(symbol: str) -> dict[str, float]:
    """Return {YYYY-MM-DD: adjusted close}, full history (needs full output)."""
    resp = requests.get(AV_URL, params={
        "function": "TIME_SERIES_DAILY_ADJUSTED", "symbol": symbol,
        "outputsize": "full", "apikey": _av_key(),
    }, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if "Error Message" in data or "Note" in data or "Information" in data:
        raise RuntimeError(f"Alpha Vantage returned no price data for {symbol}: "
                           f"{data.get('Error Message') or data.get('Note') or data.get('Information')}")
    series = data.get("Time Series (Daily)")
    if not series:
        raise RuntimeError(f"No daily series for {symbol}")
    return {d: float(v["5. adjusted close"]) for d, v in series.items()}


def latest_price(symbol: str) -> tuple[float, str]:
    """Return (price, date) from the most recent close in the daily series."""
    closes = daily_adjusted_closes(symbol)
    last_day = max(closes)
    return closes[last_day], last_day


def daily_returns(closes: dict[str, float], start: str | None = None) -> dict[str, float]:
    days = sorted(closes)
    if start:
        days = [d for d in days if d >= start]
    out = {}
    for prev, cur in zip(days, days[1:]):
        out[cur] = closes[cur] / closes[prev] - 1
    return out


def beta(stock_returns: dict[str, float], market_returns: dict[str, float]) -> tuple[float, int]:
    """Raw OLS beta on overlapping dates. Returns (beta, number of observations)."""
    common = sorted(set(stock_returns) & set(market_returns))
    if len(common) < 30:
        raise ValueError(f"Only {len(common)} overlapping days for beta")
    x = [market_returns[d] for d in common]
    y = [stock_returns[d] for d in common]
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    var = sum((a - mx) ** 2 for a in x)
    return cov / var, len(common)


def latest_fred(series_id: str) -> float:
    """Latest numeric observation for a FRED series, in percent."""
    resp = requests.get(FRED_URL, params={
        "series_id": series_id, "api_key": _fred_key(), "file_type": "json",
        "sort_order": "desc", "limit": 10,
    }, timeout=30)
    resp.raise_for_status()
    for obs in resp.json()["observations"]:
        if obs["value"] != ".":
            return float(obs["value"])
    raise RuntimeError(f"No recent value for FRED series {series_id}")


def years_between(start: str, end: str) -> float:
    a = datetime.strptime(start, "%Y-%m-%d")
    b = datetime.strptime(end, "%Y-%m-%d")
    return (b - a).days / 365.25
