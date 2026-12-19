import math

import pytest

from valuation.risk import (
    annualized_return, annualized_vol, daily_returns, max_drawdown, sharpe, sortino, correlation,
    jensen_alpha,
)


def test_max_drawdown_hand_check():
    closes = {"2024-01-01": 100, "2024-01-02": 120, "2024-01-03": 90, "2024-01-04": 130}
    assert max_drawdown(closes) == pytest.approx(90 / 120 - 1)


def test_daily_returns_order():
    closes = {"2024-01-01": 100, "2024-01-02": 110, "2024-01-03": 99}
    assert daily_returns(closes) == [pytest.approx(0.10), pytest.approx(-0.10)]


def test_vol_zero_for_constant_returns():
    assert annualized_vol([0.01] * 10) == pytest.approx(0.0)


def test_vol_scales_with_sqrt_252():
    rets = [0.01, -0.01] * 10
    m = 0.0
    var = sum((r - m) ** 2 for r in rets) / (len(rets) - 1)
    assert annualized_vol(rets) == pytest.approx(math.sqrt(var) * math.sqrt(252))


def test_sharpe_formula():
    assert sharpe(0.12, 0.20, 0.04) == pytest.approx(0.4)


def test_sortino_none_without_downside():
    assert sortino(0.10, [0.01, 0.02, 0.03], 0.0) is None


def test_correlation_perfect():
    assert correlation([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)


def test_jensen_alpha():
    # stock 12%, market 10%, beta 1, rf 4%: CAPM expects 10%, so alpha = 2%
    assert jensen_alpha(0.12, 0.10, 1.0, 0.04) == pytest.approx(0.02)


def test_annualized_return_one_year():
    days = [f"d{i:04d}" for i in range(252)]  # sortable labels
    closes = {d: (1.10 if i == len(days) - 1 else 1.0) for i, d in enumerate(days)}
    assert annualized_return(closes) == pytest.approx(1.10 ** (252 / 251) - 1)
