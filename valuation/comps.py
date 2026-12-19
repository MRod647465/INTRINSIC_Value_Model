"""Comparable-company engine. Pure functions.

Stage 1: peers are chosen by SIC code and financial similarity. Stage 2 (business-text and
segment similarity, which makes peers pure play) plugs into similarity() later.
"""

from __future__ import annotations

import math
import statistics

# Similarity weights from the agreed spec. Each feature is scaled by a typical range so that
# one feature cannot dominate the others.
WEIGHTS = {"growth": 0.25, "ebitda_margin": 0.25, "leverage": 0.20, "capex_intensity": 0.15, "log_size": 0.15}
SCALES = {"growth": 0.10, "ebitda_margin": 0.10, "leverage": 2.0, "capex_intensity": 0.05, "log_size": 2.0}
MULTIPLES = ["pe", "ev_ebitda", "price_to_sales", "price_to_book"]


def _latest(series: dict[int, float]) -> float | None:
    return series[max(series)] if series else None


def _cagr(series: dict[int, float]) -> float | None:
    years = sorted(series)
    if len(years) < 2:
        return None
    a, b = series[years[0]], series[years[-1]]
    if a <= 0 or b <= 0:
        return None
    return (b / a) ** (1 / (years[-1] - years[0])) - 1


def features(metrics: dict[str, dict[int, float]], market_cap: float, net_debt: float) -> dict | None:
    """Financial profile used for similarity. None when the company lacks core data."""
    rev = metrics.get("revenue", {})
    op = _latest(metrics.get("operating_income", {}))
    da = _latest(metrics.get("da", {}))
    capex = _latest(metrics.get("capex", {}))
    rev_now = _latest(rev)
    if not rev_now or rev_now <= 0 or op is None or da is None or market_cap <= 0:
        return None
    ebitda = op + da
    growth = _cagr(rev)
    return {
        "growth": growth if growth is not None else 0.0,
        "ebitda_margin": ebitda / rev_now,
        "leverage": max(min(net_debt / ebitda, 10.0), -10.0) if ebitda > 0 else 10.0,
        "capex_intensity": (capex or 0.0) / rev_now,
        "log_size": math.log(market_cap),
    }


def similarity(target: dict, peer: dict) -> float:
    """0 to 100. 100 means identical on every feature."""
    d = 0.0
    for k, w in WEIGHTS.items():
        d += w * min(abs(target[k] - peer[k]) / SCALES[k], 1.0)
    return max(0.0, 100.0 * (1 - d))


def multiples(metrics: dict[str, dict[int, float]], price: float, shares: float,
              net_debt: float) -> dict[str, float | None]:
    rev = _latest(metrics.get("revenue", {}))
    eps = _latest(metrics.get("eps_diluted", {}))
    eq = _latest(metrics.get("equity", {}))
    op = _latest(metrics.get("operating_income", {}))
    da = _latest(metrics.get("da", {}))
    mcap = price * shares
    ebitda = (op + da) if op is not None and da is not None else None
    bvps = eq / shares if eq and shares else None
    return {
        "pe": price / eps if eps and eps > 0 else None,
        "ev_ebitda": (mcap + net_debt) / ebitda if ebitda and ebitda > 0 else None,
        "price_to_sales": mcap / rev if rev and rev > 0 else None,
        "price_to_book": price / bvps if bvps and bvps > 0 else None,
    }


def stats(values: list[float]) -> dict | None:
    """Median and quartiles after removing values more than 3x away from the median."""
    vals = [v for v in values if v is not None and v > 0]
    if len(vals) < 2:
        return None
    med = statistics.median(vals)
    vals = [v for v in vals if med / 3 <= v <= med * 3]
    if len(vals) < 2:
        return None
    q = statistics.quantiles(vals, n=4)
    return {"p25": q[0], "median": statistics.median(vals), "p75": q[2], "count": len(vals)}


def implied_values(target: dict, peer_stats: dict[str, dict | None]) -> dict[str, float | None]:
    """Implied value per share from each multiple. target holds eps, ebitda, revenue, bvps,
    net_debt, shares."""
    out: dict[str, float | None] = {}
    s = peer_stats.get("pe")
    out["pe"] = s["median"] * target["eps"] if s and target.get("eps", 0) > 0 else None
    s = peer_stats.get("ev_ebitda")
    if s and target.get("ebitda", 0) > 0 and target.get("shares", 0) > 0:
        out["ev_ebitda"] = (s["median"] * target["ebitda"] - target["net_debt"]) / target["shares"]
    else:
        out["ev_ebitda"] = None
    s = peer_stats.get("price_to_sales")
    out["price_to_sales"] = (s["median"] * target["revenue"] / target["shares"]
                             if s and target.get("revenue", 0) > 0 and target.get("shares", 0) > 0 else None)
    s = peer_stats.get("price_to_book")
    out["price_to_book"] = s["median"] * target["bvps"] if s and target.get("bvps", 0) > 0 else None
    return out


def comps_value(implied: dict[str, float | None]) -> float | None:
    """Median of the implied values that exist. Earnings-based multiples are weighted first."""
    vals = [implied[k] for k in ("pe", "ev_ebitda") if implied.get(k) is not None and implied[k] > 0]
    if not vals:
        vals = [v for v in implied.values() if v is not None and v > 0]
    return statistics.median(vals) if vals else None


def confidence(peer_count: int, avg_score: float) -> str:
    if peer_count >= 5 and avg_score >= 70:
        return "high"
    if peer_count >= 3:
        return "medium"
    return "low"
