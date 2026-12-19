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
                              cost_eq: float, retention: float = 1.0) -> float | None:
    """Residual income value per share over the ROE series (one entry per year).

    Excess return each year = (ROE - cost of equity) * opening book value.
    Book value rolls forward by the retention ratio (1 minus the dividend payout ratio).
    Excess returns after the forecast window are assumed to be zero.
    """
    if book_value_ps <= 0 or not roe_series or cost_eq <= 0:
        return None
    bv = book_value_ps
    value = bv
    for t, roe in enumerate(roe_series, start=1):
        residual = (roe - cost_eq) * bv
        value += residual / (1 + cost_eq) ** t
        bv = bv + roe * retention * bv
    return value


TERMINAL_CAPEX_TO_DA = 1.1


def project_fcf(revenue0: float, growth_path: list[float], op_margin: float, tax_rate: float,
                da_pct: float, capex_pct: float, nwc_pct: float, sbc_pct: float) -> list[float]:
    """Bottom-up free cash flow, one value per forecast year.

    FCF = NOPAT + D&A - capex - change in net working capital - stock-based compensation.
    Revenue follows growth_path. Operating margin, D&A, working capital and SBC are held at
    historical levels. Capex fades linearly from its historical rate to a terminal rate of
    TERMINAL_CAPEX_TO_DA times D&A, so heavy spending today does not run forever, and the
    terminal year still funds some growth.
    """
    fcf: list[float] = []
    rev_prev = revenue0
    nwc_prev = nwc_pct * revenue0
    n = len(growth_path)
    terminal_capex_pct = da_pct * TERMINAL_CAPEX_TO_DA
    for t, g in enumerate(growth_path):
        rev = rev_prev * (1 + g)
        nopat = rev * op_margin * (1 - tax_rate)
        da = rev * da_pct
        frac = (t + 1) / n
        capex = rev * (capex_pct + (terminal_capex_pct - capex_pct) * frac)
        nwc = nwc_pct * rev
        sbc = rev * sbc_pct
        fcf.append(nopat + da - capex - (nwc - nwc_prev) - sbc)
        rev_prev, nwc_prev = rev, nwc
    return fcf


def dcf_from_fcf(fcf_path: list[float], terminal_growth: float, discount_rate: float,
                 net_debt: float, shares: float, mid_year: bool = True) -> float | None:
    """Discount a forecast FCF series plus a Gordon terminal value; return value per share."""
    if shares <= 0 or not fcf_path or discount_rate <= terminal_growth:
        return None
    pv = 0.0
    n = len(fcf_path)
    for t, cf in enumerate(fcf_path, start=1):
        period = t - 0.5 if mid_year else t
        pv += cf / (1 + discount_rate) ** period
    tv = fcf_path[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv += tv / (1 + discount_rate) ** (n - 0.5 if mid_year else n)
    return (pv - net_debt) / shares


def dcf_terminal_share(fcf_path: list[float], terminal_growth: float, discount_rate: float,
                       mid_year: bool = True) -> float | None:
    """Share of enterprise value that comes from the terminal value (0 to 1)."""
    if not fcf_path or discount_rate <= terminal_growth:
        return None
    n = len(fcf_path)
    pv_fcf = sum(cf / (1 + discount_rate) ** (t - 0.5 if mid_year else t)
                 for t, cf in enumerate(fcf_path, start=1))
    tv = fcf_path[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv_tv = tv / (1 + discount_rate) ** (n - 0.5 if mid_year else n)
    total = pv_fcf + pv_tv
    return pv_tv / total if total > 0 else None
