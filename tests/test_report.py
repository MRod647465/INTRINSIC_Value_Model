import math
from datetime import date, timedelta

import pytest

from valuation.report import build_report

# Invented numbers for testing the logic only. Not real company data.
YEARS = [2019, 2020, 2021, 2022, 2023]


def _series(vals):
    return dict(zip(YEARS, vals))


def _metrics(**over):
    m = {
        "revenue": _series([100, 110, 121, 133, 146]),
        "cfo": _series([20, 22, 24, 26, 28]),
        "capex": _series([5, 5, 5, 5, 5]),
        "net_income": _series([10, 11, 12, 13, 14]),
        "eps_diluted": _series([1.0, 1.1, 1.2, 1.3, 1.4]),
        "equity": _series([100, 110, 120, 130, 140]),
        "cash": _series([30] * 5),
        "debt_long_term": _series([40] * 5),
        "shares_diluted": _series([10] * 5),
    }
    m.update(over)
    return m


def _run(metrics, **kw):
    args = dict(ticker="TEST", metrics=metrics, tags={}, price=20.0, price_date="2023-12-29",
                raw_beta=1.0, beta_obs=800, rf_pct=4.0, aaa_pct=5.0, as_of="test")
    args.update(kw)
    return build_report(**args)


def test_all_models_run_on_healthy_company():
    r = _run(_metrics())
    for name in ["dcf", "graham_number", "graham_revised", "residual_income"]:
        assert r["models"][name]["value"] is not None, name
    assert r["composite"]["value"] is not None


def test_graham_number_matches_formula():
    r = _run(_metrics())
    # EPS 1.4, BVPS = 140/10 = 14
    assert r["models"]["graham_number"]["value"] == math.sqrt(22.5 * 1.4 * 14)


def test_negative_eps_excludes_graham_models_with_reason():
    m = _metrics(eps_diluted=_series([-1, -1, -1, -1, -1]))
    r = _run(m)
    assert r["models"]["graham_number"]["value"] is None
    assert r["models"]["graham_number"]["excluded_reason"]
    assert r["models"]["graham_revised"]["excluded_reason"]


def test_negative_fcf_excludes_dcf():
    m = _metrics(cfo=_series([1, 1, 1, 1, 1]), capex=_series([50] * 5))
    r = _run(m)
    assert r["models"]["dcf"]["value"] is None
    assert "cash flow" in r["models"]["dcf"]["excluded_reason"].lower() or \
           "margin" in r["models"]["dcf"]["excluded_reason"].lower()


def test_debt_free_uses_cost_of_equity():
    m = _metrics(debt_long_term=_series([0] * 5))
    r = _run(m)
    assert r["discount_rate"]["discount_rate_used"] == r["discount_rate"]["cost_of_equity"]


def test_short_beta_history_is_noted():
    r = _run(_metrics(), beta_obs=400)
    assert any("3 years" in n for n in r["notes"])


from valuation.report import classify_stage  # noqa: E402


def test_stage_high_growth():
    rev = {2019: 100, 2023: 250}  # ~26% CAGR
    ni = {2021: 5, 2022: 6, 2023: 7}
    assert classify_stage(rev, ni) == "high_growth"


def test_stage_unprofitable():
    rev = {2019: 100, 2023: 120}
    ni = {2021: -5, 2022: -6, 2023: -7}
    assert classify_stage(rev, ni) == "early_or_unprofitable"


def test_stage_declining():
    rev = {2019: 100, 2023: 80}
    ni = {2021: 5, 2022: 6, 2023: 7}
    assert classify_stage(rev, ni) == "declining"


def test_composite_uses_stage_weights():
    r = _run(_metrics())
    weights = r["composite"]["weights_used"]
    assert abs(sum(weights.values()) - 1.0) < 1e-9


from valuation.report import is_financial  # noqa: E402


def test_financial_sic_routes_away_from_dcf():
    r = _run(_metrics(), sic=6021)  # national commercial bank
    assert r["stage"] == "financial"
    assert r["models"]["dcf"]["value"] is None
    assert "Financial company" in r["models"]["dcf"]["excluded_reason"]
    assert r["models"]["residual_income"]["value"] is not None


def test_non_financial_sic_keeps_dcf():
    assert not is_financial(3571)
    assert is_financial(6798)


def test_negative_working_capital_is_floored():
    # Current assets well below current liabilities -> negative NWC
    m = _metrics(current_assets=_series([10] * 5), current_liabilities=_series([50] * 5))
    r = _run(m)
    assert any("held at zero change" in n for n in r["notes"])


def test_dividends_reduce_residual_income_value():
    base = _run(_metrics())["models"]["residual_income"]["value"]
    paid = _run(_metrics(dividends=_series([8] * 5)))["models"]["residual_income"]["value"]
    assert paid < base


def _closes(start=100.0, drift=0.0005, n=1300):
    """Synthetic, deterministic price path. Labels are sortable and in time order."""
    out = {}
    p = start
    for i in range(n):
        p *= 1 + drift + (0.01 if i % 2 == 0 else -0.01)
        out[(date(2019, 1, 1) + timedelta(days=i)).isoformat()] = p
    return out


def test_horizons_current_equals_composite():
    r = _run(_metrics())
    assert r["horizons"]["current"]["rolled_forward"] == pytest.approx(r["composite"]["value"])


def test_horizons_grow_at_cost_of_equity_without_dividends():
    r = _run(_metrics(dividends=_series([0] * 5)))
    v0 = r["composite"]["value"]
    ke = r["discount_rate"]["cost_of_equity"]
    assert r["horizons"]["1y"]["rolled_forward"] == pytest.approx(v0 * (1 + ke))


def test_risk_block_populated_with_price_history():
    stock = _closes()
    spy = _closes(drift=0.0004)
    r = _run(_metrics(), stock_closes=stock, spy_closes=spy)
    assert r["risk"] is not None
    for key in ["annualized_volatility", "sharpe", "max_drawdown"]:
        assert key in r["risk"]["3y"]
    assert r["risk"]["3y"]["max_drawdown"] <= 0


def test_comps_model_included_when_available():
    comps = {"status": "ok", "value": 150.0, "peers": [], "peer_count": 3}
    r = _run(_metrics(), comps=comps)
    assert r["models"]["comps"]["value"] == 150.0


def test_comps_excluded_with_reason_when_unavailable():
    r = _run(_metrics(), comps={"status": "not available", "reason": "No peers."})
    assert r["models"]["comps"]["value"] is None
    assert r["models"]["comps"]["excluded_reason"] == "No peers."


def test_stage_weights_sum_to_one():
    from valuation.report import STAGE_WEIGHTS
    for stage, w in STAGE_WEIGHTS.items():
        assert abs(sum(w.values()) - 1.0) < 1e-9, stage
