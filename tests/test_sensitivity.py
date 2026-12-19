import pytest

from valuation.sensitivity import growth_path, monte_carlo, sensitivity_tables, value


def _params(**over):
    base = {
        "revenue0": 100.0, "op_margin": 0.20, "tax_rate": 0.0, "da_pct": 0.0,
        "capex_pct": 0.0, "nwc_pct": 0.0, "sbc_pct": 0.0, "net_debt": 0.0, "shares": 10.0,
        "price": 50.0, "g0": 0.0, "disc": 0.10, "tg": 0.0,
    }
    base.update(over)
    from valuation.sensitivity import fcf_path
    base["_base_path"] = fcf_path(base)
    return base


def test_growth_path_fades_to_terminal():
    path = growth_path(0.12, 0.025)
    assert path[-1] == pytest.approx(0.025)
    assert len(path) == 10


def test_zero_growth_no_reinvestment_matches_perpetuity():
    # FCF = 20 each year (margin 20%, no tax), perpetuity at 10% with mid-year discounting
    p = _params()
    v = value(p)
    assert v == pytest.approx(sum(20 / 1.1 ** (t - 0.5) for t in range(1, 11)) / 10
                              + (20 * 1.0 / 0.10) / 1.1 ** 9.5 / 10, rel=1e-6)


def test_tables_have_expected_shape():
    p = _params(disc=0.10, tg=0.025, g0=0.05)
    p["_base_path"] = p["_base_path"]
    t = sensitivity_tables(p)
    assert len(t["dcf_discount_terminal"]["rows"]) == 9
    assert len(t["dcf_discount_terminal"]["cols"]) == 5
    assert len(t["dcf_growth_discount"]["rows"]) == 7
    assert len(t["dcf_horizon_discount"]["cols"]) == 4


def test_monte_carlo_is_reproducible_and_bounded():
    p = _params(disc=0.10, tg=0.025, g0=0.05)
    a = monte_carlo(p, n=300, seed=7)
    b = monte_carlo(p, n=300, seed=7)
    assert a["summary"]["current"]["median"] == pytest.approx(b["summary"]["current"]["median"])
    s = a["summary"]["current"]
    assert s["p5"] <= s["median"] <= s["p95"]
    assert 0.0 <= s["prob_above_price"] <= 1.0
