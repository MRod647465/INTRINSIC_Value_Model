import math

import pytest

from valuation.models import (
    blume_beta,
    cost_of_equity,
    dcf_per_share,
    graham_number,
    graham_revised,
    residual_income_per_share,
    wacc,
)


def test_cost_of_equity_capm():
    # 4% + 1.2 * 5% = 10%
    assert cost_of_equity(0.04, 1.2, 0.05) == pytest.approx(0.10)


def test_cost_of_equity_adds_premiums():
    assert cost_of_equity(0.04, 1.0, 0.05, size_premium=0.01, company_premium=0.02) == pytest.approx(0.12)


def test_wacc_market_weights():
    # E=60, D=40 -> 0.6*10% + 0.4*5%*(1-0.25) = 6% + 1.5% = 7.5%
    assert wacc(0.10, 0.05, 0.25, 60, 40) == pytest.approx(0.075)


def test_blume_beta():
    assert blume_beta(1.0) == pytest.approx(1.0)
    assert blume_beta(0.0) == pytest.approx(0.33)


def test_dcf_zero_growth_is_perpetuity():
    # FCF 100 flat forever at 10%: value = 100 / 0.10 = 1000 total, 10 shares -> 100/share
    v = dcf_per_share(100, [0.0], terminal_growth=0.0, discount_rate=0.10,
                      net_debt=0, shares=10, mid_year=False)
    assert v == pytest.approx(100.0)


def test_dcf_subtracts_net_debt():
    v = dcf_per_share(100, [0.0], terminal_growth=0.0, discount_rate=0.10,
                      net_debt=500, shares=10, mid_year=False)
    assert v == pytest.approx(50.0)


def test_dcf_not_applicable_on_negative_fcf():
    assert dcf_per_share(-100, [0.05], 0.02, 0.09, 0, 10) is None


def test_dcf_rejects_growth_above_discount_rate():
    assert dcf_per_share(100, [0.05], terminal_growth=0.10, discount_rate=0.09,
                         net_debt=0, shares=10) is None


def test_graham_number():
    # sqrt(22.5 * 4 * 20) = sqrt(1800)
    assert graham_number(4, 20) == pytest.approx(math.sqrt(1800))


def test_graham_number_not_applicable_on_loss():
    assert graham_number(-1, 20) is None


def test_graham_revised_hand_check():
    # 2 * (8.5 + 2*7) * 4.4 / 4.4 = 2 * 22.5 = 45
    assert graham_revised(2, 7, 4.4) == pytest.approx(45.0)


def test_residual_income_one_year():
    # BV 10, ROE 20%, ke 10%: residual = 0.10 * 10 = 1, discounted 1/1.1
    v = residual_income_per_share(10, [0.20], 0.10)
    assert v == pytest.approx(10 + 1 / 1.1)


def test_residual_income_not_applicable_on_negative_equity():
    assert residual_income_per_share(-5, [0.1], 0.09) is None
