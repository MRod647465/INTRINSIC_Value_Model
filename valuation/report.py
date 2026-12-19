"""Assemble a company report from inputs. build_report() is pure and testable;
main() fetches live data and writes data/<TICKER>.json.

Version 1 scope: DCF (FCF as a share of revenue), Graham Number, Graham revised,
residual income. Comps, sensitivities, Monte Carlo and the stage weighting come later.
"""

from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from valuation.models import (
    blume_beta,
    cost_of_equity,
    dcf_per_share,
    graham_number,
    graham_revised,
    residual_income_per_share,
    wacc,
)

ERP = 0.05
TERMINAL_GROWTH = 0.025
MAX_STAGE1_GROWTH = 0.12
FADE_YEARS = 10
DEFAULT_TAX = 0.21
CREDIT_SPREAD = 0.015


def _last(series: dict[int, float], n: int = 1) -> list[float]:
    years = sorted(series)[-n:]
    return [series[y] for y in years]


def _cagr(series: dict[int, float]) -> float | None:
    years = sorted(series)
    if len(years) < 2:
        return None
    first, last = series[years[0]], series[years[-1]]
    span = years[-1] - years[0]
    if first <= 0 or last <= 0 or span <= 0:
        return None
    return (last / first) ** (1 / span) - 1


def _growth_path(g0: float) -> list[float]:
    """Linear fade from g0 to terminal growth over FADE_YEARS."""
    path = []
    for t in range(1, FADE_YEARS + 1):
        frac = t / FADE_YEARS
        path.append(g0 + (TERMINAL_GROWTH - g0) * frac)
    return path


def build_report(ticker: str, metrics: dict[str, dict[int, float]], tags: dict[str, str | None],
                 price: float, price_date: str, raw_beta: float, beta_obs: int,
                 rf_pct: float, aaa_pct: float, as_of: str) -> dict:
    """metrics: {name: {fiscal_year: value}} for revenue, net_income, eps_diluted, cfo, capex,
    equity, cash, debt_long_term, shares_diluted."""
    notes: list[str] = []
    excluded: dict[str, str] = {}

    rev = metrics.get("revenue", {})
    cfo = metrics.get("cfo", {})
    capex = metrics.get("capex", {})
    eq = metrics.get("equity", {})
    ni = metrics.get("net_income", {})
    eps = metrics.get("eps_diluted", {})
    cash = metrics.get("cash", {})
    debt = metrics.get("debt_long_term", {})
    shares_series = metrics.get("shares_diluted", {})

    latest_rev = _last(rev)[0] if rev else None
    shares = _last(shares_series)[0] if shares_series else None
    equity = _last(eq)[0] if eq else None
    cash_now = _last(cash)[0] if cash else 0.0
    debt_now = _last(debt)[0] if debt else 0.0
    eps_now = _last(eps)[0] if eps else None
    if shares is None or shares <= 0:
        raise ValueError(f"{ticker}: no diluted share count")
    market_equity = price * shares
    net_debt = debt_now - cash_now

    beta_adj = blume_beta(raw_beta)
    rf = rf_pct / 100
    cost_eq = cost_of_equity(rf, beta_adj, ERP)

    # Cost of debt: fallback to risk-free plus a spread; tax rate: fallback default.
    cost_debt = rf + CREDIT_SPREAD
    tax = DEFAULT_TAX
    if debt_now > 0:
        disc = wacc(cost_eq, cost_debt, tax, market_equity, debt_now)
    else:
        disc = cost_eq
        notes.append("No debt reported; WACC equals cost of equity.")

    # --- DCF ---
    dcf_val = None
    fcf_series = {y: cfo[y] - capex.get(y, 0.0) for y in cfo if y in capex or capex == {}}
    if not fcf_series or latest_rev is None or not rev:
        excluded["dcf"] = "Missing revenue or cash flow data."
    else:
        recent_years = sorted(fcf_series)[-3:]
        margins = [fcf_series[y] / rev[y] for y in recent_years if y in rev and rev[y] > 0]
        if len(margins) < 1:
            excluded["dcf"] = "Cannot compute FCF margin."
        else:
            margin = sum(margins) / len(margins)
            if margin <= 0:
                excluded["dcf"] = "Average FCF margin is not positive."
            else:
                g_hist = _cagr(rev)
                g0 = min(max(g_hist or 0.0, 0.0), MAX_STAGE1_GROWTH)
                path = _growth_path(g0)
                base = margin * latest_rev
                dcf_val = dcf_per_share(base, path, TERMINAL_GROWTH, disc, net_debt, shares,
                                        mid_year=True)
                if dcf_val is None:
                    excluded["dcf"] = "Discount rate does not exceed terminal growth."
                notes.append(f"DCF: FCF margin {margin:.1%} from last {len(margins)} years; "
                             f"stage 1 revenue growth starts at {g0:.1%}, fading to "
                             f"{TERMINAL_GROWTH:.1%}.")

    # --- Graham Number ---
    bvps = equity / shares if equity is not None else None
    graham = None
    if eps_now is None or bvps is None:
        excluded["graham_number"] = "Missing EPS or equity."
    else:
        graham = graham_number(eps_now, bvps)
        if graham is None:
            excluded["graham_number"] = "EPS or book value is not positive."

    # --- Graham revised ---
    graham_rev = None
    eps_cagr = _cagr(eps) if eps else None
    if eps_now is None or eps_now <= 0:
        excluded["graham_revised"] = "EPS is not positive."
    elif eps_cagr is None:
        excluded["graham_revised"] = "Not enough EPS history for growth estimate."
    else:
        g_pct = min(max(eps_cagr, 0.0), 0.15) * 100
        graham_rev = graham_revised(eps_now, g_pct, aaa_pct)

    # --- Residual income ---
    ri = None
    roe_series = []
    for y in sorted(ni):
        if y in eq and eq[y] > 0:
            roe_series.append(ni[y] / eq[y])
    roe_series = roe_series[-3:]
    if equity is None or equity <= 0:
        excluded["residual_income"] = "Equity is not positive."
    elif len(roe_series) < 3:
        excluded["residual_income"] = "Fewer than 3 years of ROE history."
    else:
        ri = residual_income_per_share(bvps, roe_series, cost_eq)
        if ri is None:
            excluded["residual_income"] = "Model inputs not valid."

    values = {
        "dcf": dcf_val,
        "graham_number": graham,
        "graham_revised": graham_rev,
        "residual_income": ri,
    }
    applicable = {k: v for k, v in values.items() if v is not None}
    composite = statistics.median(applicable.values()) if applicable else None
    margin_of_safety = (composite / price - 1) if composite else None

    if raw_beta is None or beta_obs < 750:
        notes.append(f"Beta uses only {beta_obs} overlapping trading days (under 3 years).")

    return {
        "ticker": ticker.upper(),
        "as_of": as_of,
        "price": {"value": price, "date": price_date, "source": "Alpha Vantage quote"},
        "discount_rate": {
            "risk_free": rf, "raw_beta": raw_beta, "blume_beta": beta_adj,
            "beta_observations": beta_obs, "erp": ERP, "cost_of_equity": cost_eq,
            "cost_of_debt": cost_debt, "tax_rate": tax, "discount_rate_used": disc,
            "source": "FRED DGS10; beta from Tiingo daily prices vs SPY",
        },
        "inputs": {
            "latest_revenue": latest_rev, "shares_diluted": shares, "book_value_per_share": bvps,
            "eps_diluted": eps_now, "net_debt": net_debt, "aaa_yield_pct": aaa_pct,
            "tags_used": {k: v for k, v in tags.items()},
        },
        "models": {k: {"value": v, "excluded_reason": excluded.get(k)} for k, v in values.items()},
        "composite": {"median_value": composite, "margin_of_safety": margin_of_safety,
                      "method": "Median of applicable models (stage weights come in a later version)"},
        "notes": notes,
    }


def main(ticker: str) -> None:
    from ingest import edgar, market

    cik = edgar.ticker_to_cik(ticker)
    facts = edgar.fetch_facts(cik)
    metrics: dict[str, dict[int, float]] = {}
    tags: dict[str, str | None] = {}
    for name in edgar.TAGS:
        unit = "shares" if name == "shares_diluted" else "USD"
        if name == "eps_diluted":
            unit = "USD/shares"
        series, tag = edgar.extract_metric(facts, name, unit)
        metrics[name] = series
        tags[name] = tag
        print(f"{name}: tag={tag} fiscal_years={sorted(series)}")

    price, price_date = market.latest_price(ticker)
    stock_closes = market.daily_adjusted_closes(ticker)
    spy_closes = market.daily_adjusted_closes("SPY")
    stock_ret = market.daily_returns(stock_closes)
    spy_ret = market.daily_returns(spy_closes)
    five_years_ago = str(int(price_date[:4]) - 5) + price_date[4:]
    stock_ret = {d: r for d, r in stock_ret.items() if d >= five_years_ago}
    spy_ret = {d: r for d, r in spy_ret.items() if d >= five_years_ago}
    raw_beta, n = market.beta(stock_ret, spy_ret)

    rf_pct = market.latest_fred("DGS10")
    aaa_pct = market.latest_fred("AAA")

    report = build_report(ticker, metrics, tags, price, price_date, raw_beta, n,
                          rf_pct, aaa_pct,
                          as_of=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    out = Path("data") / f"{ticker.upper()}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
