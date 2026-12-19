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


from valuation.models import dcf_from_fcf, project_fcf  # noqa: E402


def test_project_fcf_no_growth_no_reinvestment():
    # Revenue 100 flat, 10% margin, 0 tax, no D&A/capex/NWC/SBC -> FCF = 10 each year
    path = project_fcf(100, [0.0, 0.0], 0.10, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert path == [pytest.approx(10.0), pytest.approx(10.0)]


def test_project_fcf_nopat_and_sbc():
    # Revenue 100 -> 110 (10% growth), margin 20%, tax 25%, SBC 1% of revenue
    path = project_fcf(100, [0.10], 0.20, 0.25, 0.0, 0.0, 0.0, 0.01)
    expected = 110 * 0.20 * 0.75 - 110 * 0.01
    assert path == [pytest.approx(expected)]


def test_project_fcf_capex_fades_to_terminal():
    # Single year: capex fades fully to 1.1 * D&A (5% * 1.1 = 5.5% of 100 = 5.5)
    # FCF = NOPAT 0 + D&A 5 - capex 5.5 = -0.5
    path = project_fcf(100, [0.0], 0.0, 0.0, 0.05, 0.01, 0.0, 0.0)
    assert path == [pytest.approx(-0.5)]


def test_project_fcf_capex_midpoint_fade():
    # Two years, capex from 2% to 4.4% (1.1 * 4%): year 1 at 3.2%, year 2 at 4.4%
    path = project_fcf(100, [0.0, 0.0], 0.0, 0.0, 0.04, 0.02, 0.0, 0.0)
    assert path == [pytest.approx(0.8), pytest.approx(-0.4)]  # D&A 4 - capex 3.2, then D&A 4 - capex 4.4


def test_dcf_from_fcf_matches_perpetuity():
    v = dcf_from_fcf([100.0], 0.0, 0.10, 0.0, 10, mid_year=False)
    assert v == pytest.approx(100.0)
