"""Core valuation models. Pure functions: inputs in, per-share value out.

Every function returns a float, or None when the model does not apply
(the caller records the reason).
"""

from __future__ import annotations

import math


def cost_of_equity(rf: float, beta: float, erp: float = 0.05,
                   size_premium: float = 0.0, company_premium: float = 0.0) -> float:
    """CAPM build-up: rf + beta * ERP + size premium + company-specific premium."""
    return rf + beta * erp + size_premium + company_premium


def wacc(cost_eq: float, cost_debt: float, tax_rate: float,
         market_equity: float, total_debt: float) -> float:
    """Weighted average cost of capital using market-value weights."""
    v = market_equity + total_debt
    if v <= 0:
        raise ValueError("Total capital must be positive")
    return (market_equity / v) * cost_eq + (total_debt / v) * cost_debt * (1 - tax_rate)


def blume_beta(raw_beta: float) -> float:
    """Blume adjustment toward 1.0."""
    return 0.67 * raw_beta + 0.33


def dcf_per_share(fcf_base: float, growth_path: list[float], terminal_growth: float,
                  discount_rate: float, net_debt: float, shares: float,
                  mid_year: bool = True) -> float | None:
    """Two-stage DCF on free cash flow to the firm.

    growth_path: yearly FCF growth rates for the explicit forecast (one per year).
    Returns None when inputs cannot support a valuation.
    """
    if shares <= 0 or fcf_base <= 0 or discount_rate <= terminal_growth:
        return None
    if terminal_growth > discount_rate:
        return None

    fcf = fcf_base
    pv = 0.0
    n = len(growth_path)
    for t, g in enumerate(growth_path, start=1):
        fcf = fcf * (1 + g)
        period = t - 0.5 if mid_year else t
        pv += fcf / (1 + discount_rate) ** period

    terminal_fcf = fcf * (1 + terminal_growth)
    tv = terminal_fcf / (discount_rate - terminal_growth)
    tv_period = n - 0.5 if mid_year else n
    pv += tv / (1 + discount_rate) ** tv_period

    equity = pv - net_debt
    return equity / shares


def graham_number(eps: float, book_value_per_share: float) -> float | None:
    """Graham Number: sqrt(22.5 * EPS * BVPS). None if either input is non-positive."""
    if eps <= 0 or book_value_per_share <= 0:
        return None
    return math.sqrt(22.5 * eps * book_value_per_share)


def graham_revised(eps: float, growth_pct: float, aaa_yield_pct: float) -> float | None:
    """Graham's 1974 revised formula: EPS * (8.5 + 2g) * 4.4 / Y.

    growth_pct is the expected growth rate in percent (e.g. 7 for 7%).
    aaa_yield_pct is the AAA corporate yield in percent (e.g. 4.5 for 4.5%).
    """
    if eps <= 0 or aaa_yield_pct <= 0:
        return None
    return eps * (8.5 + 2 * growth_pct) * 4.4 / aaa_yield_pct


def residual_income_per_share(book_value_ps: float, roe_series: list[float],
                              cost_eq: float) -> float | None:
    """Residual income value per share over the ROE series (one entry per year).

    Excess return each year = (ROE - cost of equity) * opening book value.
    Book value rolls forward by full retention (no payouts), a simplification the
    report states. Excess returns after the forecast window are assumed to be zero.
    """
    if book_value_ps <= 0 or not roe_series or cost_eq <= 0:
        return None
    bv = book_value_ps
    value = bv
    for t, roe in enumerate(roe_series, start=1):
        residual = (roe - cost_eq) * bv
        value += residual / (1 + cost_eq) ** t
        bv = bv + roe * bv
    return value
