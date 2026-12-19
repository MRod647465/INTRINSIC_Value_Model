"""Risk and return statistics from daily price history. Pure functions."""

from __future__ import annotations

import math

TRADING_DAYS = 252


def window_after(series: dict[str, float], start: str) -> dict[str, float]:
    return {d: v for d, v in series.items() if d >= start}


def daily_returns(closes: dict[str, float]) -> list[float]:
    days = sorted(closes)
    return [closes[cur] / closes[prev] - 1 for prev, cur in zip(days, days[1:])]


def annualized_return(closes: dict[str, float]) -> float | None:
    days = sorted(closes)
    if len(days) < 2:
        return None
    first, last = closes[days[0]], closes[days[-1]]
    years = (len(days) - 1) / TRADING_DAYS
    if first <= 0 or last <= 0 or years <= 0:
        return None
    return (last / first) ** (1 / years) - 1


def annualized_vol(rets: list[float]) -> float | None:
    n = len(rets)
    if n < 2:
        return None
    m = sum(rets) / n
    var = sum((r - m) ** 2 for r in rets) / (n - 1)
    return math.sqrt(var) * math.sqrt(TRADING_DAYS)


def sharpe(ann_ret: float | None, vol: float | None, rf: float) -> float | None:
    if ann_ret is None or not vol:
        return None
    return (ann_ret - rf) / vol


def sortino(ann_ret: float | None, rets: list[float], rf: float) -> float | None:
    if ann_ret is None or not rets:
        return None
    daily_rf = rf / TRADING_DAYS
    downside = [min(r - daily_rf, 0.0) for r in rets]
    dd = math.sqrt(sum(d * d for d in downside) / len(rets)) * math.sqrt(TRADING_DAYS)
    if dd == 0:
        return None
    return (ann_ret - rf) / dd


def max_drawdown(closes: dict[str, float]) -> float | None:
    """Largest peak-to-trough fall, as a negative fraction (e.g. -0.34)."""
    days = sorted(closes)
    if not days:
        return None
    peak = closes[days[0]]
    worst = 0.0
    for d in days:
        peak = max(peak, closes[d])
        worst = min(worst, closes[d] / peak - 1)
    return worst


def correlation(x: list[float], y: list[float]) -> float | None:
    n = min(len(x), len(y))
    if n < 3:
        return None
    x, y = x[-n:], y[-n:]
    mx, my = sum(x) / n, sum(y) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    vx = math.sqrt(sum((a - mx) ** 2 for a in x))
    vy = math.sqrt(sum((b - my) ** 2 for b in y))
    return cov / (vx * vy) if vx and vy else None


def jensen_alpha(stock_ann: float | None, market_ann: float | None, beta: float, rf: float) -> float | None:
    if stock_ann is None or market_ann is None:
        return None
    return stock_ann - (rf + beta * (market_ann - rf))
