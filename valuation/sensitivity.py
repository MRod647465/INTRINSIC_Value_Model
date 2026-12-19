"""Sensitivity tables and Monte Carlo for the bottom-up DCF. Pure functions.

A DCF is described by a parameter dict `p`:
  revenue0, op_margin, tax_rate, da_pct, capex_pct, nwc_pct, sbc_pct,
  net_debt, shares, price, g0 (stage 1 growth), disc (discount rate), tg (terminal growth)
"""

from __future__ import annotations

import random
import statistics

from valuation.models import dcf_from_fcf, project_fcf

FADE_YEARS = 10


def growth_path(g0: float, tg: float, years: int = FADE_YEARS) -> list[float]:
    return [g0 + (tg - g0) * (t / years) for t in range(1, years + 1)]


def fcf_path(p: dict, g0: float | None = None, op_margin: float | None = None) -> list[float]:
    return project_fcf(p["revenue0"], growth_path(g0 if g0 is not None else p["g0"], p["tg"]),
                       op_margin if op_margin is not None else p["op_margin"], p["tax_rate"],
                       p["da_pct"], p["capex_pct"], p["nwc_pct"], p["sbc_pct"])


def value(p: dict, disc: float | None = None, tg: float | None = None,
          g0: float | None = None, op_margin: float | None = None) -> float | None:
    d = disc if disc is not None else p["disc"]
    t = tg if tg is not None else p["tg"]
    if d <= t:
        return None
    path = fcf_path(p, g0=g0, op_margin=op_margin) if (g0 is not None or op_margin is not None) \
        else p["_base_path"]
    return dcf_from_fcf(path, t, d, p["net_debt"], p["shares"])


def value_at(p: dict, t: int, disc: float | None = None) -> float | None:
    """Value per share at year t, using the remaining forecast cash flows."""
    d = disc if disc is not None else p["disc"]
    if d <= p["tg"]:
        return None
    if t == 0:
        return dcf_from_fcf(p["_base_path"], p["tg"], d, p["net_debt"], p["shares"])
    if t >= len(p["_base_path"]):
        return None
    return dcf_from_fcf(p["_base_path"][t:], p["tg"], d, p["net_debt"], p["shares"])


def _rounded(x: float, step: float) -> float:
    return round(x / step) * step


def sensitivity_tables(p: dict) -> dict:
    disc0, tg0, g0 = p["disc"], p["tg"], p["g0"]
    discs = [disc0 + k * 0.005 for k in range(-4, 5)]           # 9 rows, +/-2%
    tgs = [0.015, 0.02, 0.025, 0.03, 0.035]
    t1 = {
        "title": "DCF value per share: discount rate vs terminal growth",
        "row_label": "Discount rate", "col_label": "Terminal growth",
        "rows": [f"{d:.1%}" for d in discs], "cols": [f"{t:.1%}" for t in tgs],
        "cells": [[value(p, disc=d, tg=t) for t in tgs] for d in discs],
    }
    g0s = [-0.05, 0.0, 0.03, 0.06, 0.09, 0.12, 0.15]
    d5 = [disc0 + k * 0.005 for k in range(-2, 3)]
    t2 = {
        "title": "DCF value per share: stage 1 revenue growth vs discount rate",
        "row_label": "Stage 1 growth", "col_label": "Discount rate",
        "rows": [f"{g:.0%}" for g in g0s], "cols": [f"{d:.1%}" for d in d5],
        "cells": [[value(p, disc=d, g0=g) for d in d5] for g in g0s],
    }
    horizons = [0, 1, 3, 5]
    t3 = {
        "title": "DCF-implied value per share by horizon and discount rate",
        "row_label": "Discount rate", "col_label": "Horizon",
        "rows": [f"{d:.1%}" for d in discs],
        "cols": ["Current", "1 year", "3 years", "5 years"],
        "cells": [[value_at(p, t, disc=d) for t in horizons] for d in discs],
    }
    return {"dcf_discount_terminal": t1, "dcf_growth_discount": t2, "dcf_horizon_discount": t3}


def monte_carlo(p: dict, n: int = 10000, seed: int = 42) -> dict:
    rng = random.Random(seed)
    base_margin = p["op_margin"]
    results: dict[str, list[float]] = {"current": [], "1y": [], "3y": [], "5y": []}
    horizon_t = {"current": 0, "1y": 1, "3y": 3, "5y": 5}
    for _ in range(n):
        g0 = min(max(rng.gauss(p["g0"], 0.03), -0.05), 0.15)
        tg = rng.triangular(0.015, 0.035, 0.025)
        disc = max(rng.gauss(p["disc"], 0.01), tg + 0.01)
        margin = max(rng.gauss(base_margin, 0.02), 0.01)
        path = fcf_path(p, g0=g0, op_margin=margin)
        for label, t in horizon_t.items():
            if t == 0:
                v = dcf_from_fcf(path, tg, disc, p["net_debt"], p["shares"])
            elif t < len(path):
                v = dcf_from_fcf(path[t:], tg, disc, p["net_debt"], p["shares"])
            else:
                v = None
            if v is not None:
                results[label].append(v)

    def summary(vals: list[float]) -> dict:
        if len(vals) < 20:
            return {"median": None, "p5": None, "p95": None, "prob_above_price": None}
        s = sorted(vals)
        k5 = s[int(0.05 * (len(s) - 1))]
        k95 = s[int(0.95 * (len(s) - 1))]
        return {
            "median": statistics.median(s),
            "p5": k5,
            "p95": k95,
            "prob_above_price": sum(1 for v in s if v > p["price"]) / len(s),
        }

    out = {"runs": n, "seed": seed, "summary": {k: summary(v) for k, v in results.items()}}
    current = sorted(results["current"])
    if len(current) >= 20:
        lo = current[int(0.01 * (len(current) - 1))]
        hi = current[int(0.99 * (len(current) - 1))]
        bins = 20
        width = (hi - lo) / bins if hi > lo else 1.0
        counts = [0] * bins
        for v in current:
            if lo <= v <= hi:
                idx = min(int((v - lo) / width), bins - 1)
                counts[idx] += 1
        out["histogram"] = {"start": lo, "width": width, "counts": counts,
                            "price": p["price"]}
    return out
