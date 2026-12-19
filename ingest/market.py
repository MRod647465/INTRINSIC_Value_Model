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


TIINGO_URL = "https://api.tiingo.com/tiingo/daily/{symbol}/prices"


def _tiingo_key() -> str:
    key = os.environ.get("TIINGO_API_KEY")
    if not key:
        raise RuntimeError("TIINGO_API_KEY is not set")
    return key


def daily_adjusted_closes(symbol: str) -> dict[str, float]:
    """Return {YYYY-MM-DD: split- and dividend-adjusted close} from Tiingo's daily history."""
    resp = requests.get(
        TIINGO_URL.format(symbol=symbol.lower()),
        params={"startDate": "1990-01-01", "resampleFreq": "daily"},
        headers={"Authorization": f"Token {_tiingo_key()}"},
        timeout=60,
    )
    resp.raise_for_status()
    rows = resp.json()
    out: dict[str, float] = {}
    for row in rows:
        if row.get("adjClose") is None:
            continue
        out[row["date"][:10]] = float(row["adjClose"])
    if not out:
        raise RuntimeError(f"Tiingo returned no price history for {symbol}")
    return out


def quote_price(symbol: str) -> tuple[float, str]:
    """Latest price and date from Alpha Vantage GLOBAL_QUOTE (free tier)."""
    resp = requests.get(AV_URL, params={
        "function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": _av_key(),
    }, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    q = data.get("Global Quote") or {}
    if not q.get("05. price"):
        raise RuntimeError(f"Alpha Vantage quote unavailable for {symbol}: "
                           f"{data.get('Error Message') or data.get('Note') or data.get('Information')}")
    return float(q["05. price"]), q["07. latest trading day"]


def latest_price(symbol: str) -> tuple[float, str]:
    """Return (price, date) for the report: Alpha Vantage quote."""
    return quote_price(symbol)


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


def latest_prices_bulk(symbols: list[str]) -> dict[str, float]:
    """Latest price for many tickers in one Tiingo request (keeps peer lookups within rate limits)."""
    if not symbols:
        return {}
    resp = requests.get(
        "https://api.tiingo.com/tiingo/daily/prices",
        params={"tickers": ",".join(s.lower() for s in symbols)},
        headers={"Authorization": f"Token {_tiingo_key()}"},
        timeout=60,
    )
    resp.raise_for_status()
    out: dict[str, float] = {}
    for row in resp.json():
        px = row.get("adjClose") if row.get("adjClose") is not None else row.get("close")
        if px is not None:
            out[row["ticker"].upper()] = float(px)
    return out
