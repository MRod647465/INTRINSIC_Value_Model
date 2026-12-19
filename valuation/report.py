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
    dcf_terminal_share,
    blume_beta,
    cost_of_equity,
    dcf_from_fcf,
    dcf_per_share,
    graham_number,
    graham_revised,
    project_fcf,
    residual_income_per_share,
    wacc,
)

ERP = 0.05
TERMINAL_GROWTH = 0.025
MAX_STAGE1_GROWTH = 0.12
FADE_YEARS = 10
DEFAULT_TAX = 0.21
CREDIT_SPREAD = 0.015


STAGE_WEIGHTS = {
    # Defaults from the agreed spec. Models not applicable are dropped and weights renormalized.
    "high_growth": {"dcf": 0.45, "graham_number": 0.05, "graham_revised": 0.15, "residual_income": 0.05},
    "mature": {"dcf": 0.40, "graham_number": 0.15, "graham_revised": 0.20, "residual_income": 0.10},
    "declining": {"dcf": 0.25, "graham_number": 0.20, "graham_revised": 0.20, "residual_income": 0.15},
    "early_or_unprofitable": {"dcf": 0.50, "residual_income": 0.25},
    "financial": {"residual_income": 0.60, "graham_number": 0.20, "graham_revised": 0.20},
    "unknown": {"dcf": 0.25, "graham_number": 0.25, "graham_revised": 0.25, "residual_income": 0.25},
}


def is_financial(sic: int | None) -> bool:
    """SIC 6000-6799 covers banks, insurers, brokers and REITs, where free cash flow
    does not describe the business."""
    return sic is not None and 6000 <= sic <= 6799


def classify_stage(rev: dict[int, float], ni: dict[int, float], financial: bool = False) -> str:
    """Stage from the company's own history: loss-making, growth rate, or decline."""
    if financial:
        return "financial"
    recent_ni = [ni[y] for y in sorted(ni)[-3:]]
    if recent_ni and sum(recent_ni) <= 0:
        return "early_or_unprofitable"
    g = _cagr(rev) if rev else None
    if g is None:
        return "unknown"
    if g < 0:
        return "declining"
    if g > 0.15:
        return "high_growth"
    return "mature"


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
                 rf_pct: float, aaa_pct: float, as_of: str, sic: int | None = None) -> dict:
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

    # --- DCF (bottom-up, with a margin-based fallback) ---
    dcf_val = None
    dcf_method = None
    g_hist = _cagr(rev) if rev else None
    g0 = min(max(g_hist or 0.0, 0.0), MAX_STAGE1_GROWTH)
    path = _growth_path(g0)

    def ratio(num: dict[int, float], den: dict[int, float], lo=None, hi=None) -> float | None:
        vals = [num[y] / den[y] for y in sorted(num)[-3:] if y in den and den[y] > 0]
        if not vals:
            return None
        avg = sum(vals) / len(vals)
        if lo is not None:
            avg = max(avg, lo)
        if hi is not None:
            avg = min(avg, hi)
        return avg

    financial = is_financial(sic)
    tv_share = None
    if financial:
        excluded["dcf"] = ("Financial company (SIC " + str(sic) + "): free cash flow does not "
                           "describe the business. Residual income and Graham models used.")
    elif not rev or latest_rev is None:
        excluded["dcf"] = "Missing revenue data."
    else:
        op_margin = ratio(metrics.get("operating_income", {}), rev)
        tax_rate = ratio(metrics.get("tax_expense", {}), metrics.get("pretax_income", {}), 0.0, 0.35)
        if tax_rate is None:
            tax_rate = DEFAULT_TAX
            notes.append("Tax rate not reported; default 21% used.")
        da_pct = ratio(metrics.get("da", {}), rev)
        capex_pct = ratio(capex, rev)
        sbc_pct = ratio(metrics.get("sbc", {}), rev) or 0.0
        ca = metrics.get("current_assets", {})
        cl = metrics.get("current_liabilities", {})
        nwc_pct = None
        if ca and cl:
            nwc_series = {y: ca[y] - cl[y] - cash.get(y, 0.0) for y in ca if y in cl}
            nwc_pct = ratio(nwc_series, rev)
        if nwc_pct is None:
            nwc_pct = 0.0
            notes.append("Working capital not reported; treated as zero change.")
        elif nwc_pct < 0:
            # Negative working capital would release cash as sales grow. That is a
            # favorable assumption, so the model holds it at zero for conservatism.
            notes.append(f"Working capital is negative ({nwc_pct:.1%} of revenue); held at "
                         "zero change so growth does not release cash.")
            nwc_pct = 0.0

        if op_margin is not None and da_pct is not None and capex_pct is not None and op_margin > 0:
            fcf_path = project_fcf(latest_rev, path, op_margin, tax_rate, da_pct, capex_pct,
                                   nwc_pct, sbc_pct)
            dcf_val = dcf_from_fcf(fcf_path, TERMINAL_GROWTH, disc, net_debt, shares)
            tv_share = dcf_terminal_share(fcf_path, TERMINAL_GROWTH, disc)
            dcf_method = "bottom-up"
            if tv_share is not None and tv_share > 0.75:
                notes.append(f"Terminal value is {tv_share:.0%} of DCF enterprise value, so the "
                             "result depends heavily on long-run assumptions.")
            notes.append(
                f"DCF (bottom-up): operating margin {op_margin:.1%}, tax {tax_rate:.1%}, "
                f"D&A {da_pct:.1%} of revenue, capex {capex_pct:.1%}, SBC {sbc_pct:.1%}, "
                f"working capital {nwc_pct:.1%}. Revenue growth fades from {g0:.1%} to "
                f"{TERMINAL_GROWTH:.1%}."
            )
            if dcf_val is None:
                excluded["dcf"] = "Discount rate does not exceed terminal growth."
        else:
            # Fallback: free cash flow margin, held constant.
            fcf_series = {y: cfo[y] - capex.get(y, 0.0) for y in cfo if y in capex or capex == {}}
            fcf_margin = ratio(fcf_series, rev)
            if fcf_margin is None or fcf_margin <= 0:
                excluded["dcf"] = "Missing inputs for bottom-up DCF and FCF margin is not positive."
            else:
                base = fcf_margin * latest_rev
                dcf_val = dcf_per_share(base, path, TERMINAL_GROWTH, disc, net_debt, shares)
                dcf_method = "fcf-margin fallback"
                notes.append("DCF used the fallback method: operating inputs were missing, "
                             f"so FCF margin {fcf_margin:.1%} was held constant.")
                if dcf_val is None:
                    excluded["dcf"] = "Discount rate does not exceed terminal growth."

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
    dividends = metrics.get("dividends", {})
    payout_ratios = [min(max(dividends[y] / ni[y], 0.0), 1.0)
                     for y in sorted(dividends) if y in ni and ni[y] > 0][-3:]
    payout = sum(payout_ratios) / len(payout_ratios) if payout_ratios else 0.0
    retention = 1 - payout
    if equity is None or equity <= 0:
        excluded["residual_income"] = "Equity is not positive."
    elif len(roe_series) < 3:
        excluded["residual_income"] = "Fewer than 3 years of ROE history."
    else:
        ri = residual_income_per_share(bvps, roe_series, cost_eq, retention)
        if ri is None:
            excluded["residual_income"] = "Model inputs not valid."

    values = {
        "dcf": dcf_val,
        "graham_number": graham,
        "graham_revised": graham_rev,
        "residual_income": ri,
    }
    applicable = {k: v for k, v in values.items() if v is not None}
    stage = classify_stage(rev, ni, financial)
    weights = STAGE_WEIGHTS[stage]
    used = {k: weights[k] for k in applicable if k in weights}
    total = sum(used.values())
    if applicable and total > 0:
        composite = sum(applicable[k] * w for k, w in used.items()) / total
        weights_used = {k: w / total for k, w in used.items()}
    else:
        composite = None
        weights_used = {}
    margin_of_safety = (composite / price - 1) if composite else None

    if beta_obs < 750:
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
        "dcf_method": dcf_method,
        "terminal_value_share": tv_share,
        "payout_ratio": payout,
        "stage": stage,
        "composite": {"value": composite, "margin_of_safety": margin_of_safety,
                      "weights_used": weights_used,
                      "method": "Stage-weighted average of applicable models; weights renormalized"},
        "notes": notes,
    }


def main(ticker: str) -> None:
    from ingest import edgar, market

    cik = edgar.ticker_to_cik(ticker)
    facts = edgar.fetch_facts(cik)
    sic = edgar.fetch_sic(cik)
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
                          as_of=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                          sic=sic)
    out_dir = Path("docs/data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{ticker.upper()}.json"
    out.write_text(json.dumps(report, indent=2))
    index_path = out_dir / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index[ticker.upper()] = {
        "as_of": report["as_of"], "price": report["price"]["value"],
        "composite": report["composite"]["value"], "stage": report["stage"],
    }
    index_path.write_text(json.dumps(dict(sorted(index.items())), indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
