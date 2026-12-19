import math

import pytest

from valuation.comps import comps_value, confidence, features, implied_values, multiples, similarity, stats


def _m(rev, op, da, eps, eq, capex=0.0):
    return {
        "revenue": {2022: rev * 0.8, 2023: rev},
        "operating_income": {2023: op},
        "da": {2023: da},
        "eps_diluted": {2023: eps},
        "equity": {2023: eq},
        "capex": {2023: capex},
    }


def test_identical_companies_score_100():
    m = _m(100, 20, 5, 2, 50, 3)
    f = features(m, 1000, 100)
    assert similarity(f, f) == pytest.approx(100.0)


def test_very_different_companies_score_low():
    a = features(_m(100, 20, 5, 2, 50, 3), 1000, 100)
    b = features(_m(100, -50, 5, 2, 50, 30), 10 ** 6, -500)
    assert similarity(a, b) < 40


def test_multiples_hand_check():
    m = _m(100, 20, 5, 2, 50)
    x = multiples(m, price=20, shares=10, net_debt=30)
    assert x["pe"] == pytest.approx(10.0)              # 20 / EPS 2
    assert x["ev_ebitda"] == pytest.approx((200 + 30) / 25)  # mcap 200 + net debt 30, EBITDA 25
    assert x["price_to_sales"] == pytest.approx(2.0)   # mcap 200 / revenue 100
    assert x["price_to_book"] == pytest.approx(20 / 5)  # price / BVPS 5


def test_stats_drops_extreme_outliers():
    s = stats([10, 11, 12, 13, 500])
    assert s["median"] == pytest.approx(11.5)  # median of 10, 11, 12, 13
    assert s["count"] == 4


def test_implied_pe_uses_target_eps():
    st = {"pe": {"median": 15, "p25": 12, "p75": 18, "count": 5}}
    imp = implied_values({"eps": 4}, st)
    assert imp["pe"] == pytest.approx(60)


def test_comps_value_prefers_earnings_multiples():
    assert comps_value({"pe": 60, "ev_ebitda": 40, "price_to_sales": 500}) == pytest.approx(50)


def test_confidence_levels():
    assert confidence(6, 80) == "high"
    assert confidence(3, 50) == "medium"
    assert confidence(1, 90) == "low"
