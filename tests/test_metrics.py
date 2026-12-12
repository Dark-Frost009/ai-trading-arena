"""Tests for the scorecard numbers, using small examples you can check by hand."""

import math

import pytest

from arena.metrics import daily_returns, max_drawdown, sharpe_ratio, total_return


def test_total_return_examples_from_the_brief():
    assert total_return(1_000, 1_100) == pytest.approx(0.10)   # +10%
    assert total_return(1_000, 900) == pytest.approx(-0.10)    # -10%
    assert total_return(1_000, 1_000) == 0


def test_max_drawdown_example_from_the_brief():
    assert max_drawdown([1_000, 1_200, 900]) == pytest.approx(0.25)


def test_max_drawdown_uses_the_worst_fall_not_the_last_one():
    # Falls: 100->50 is 50%; later 200->150 is only 25%. The worst one wins.
    assert max_drawdown([100, 50, 200, 150]) == pytest.approx(0.50)


def test_max_drawdown_is_zero_if_value_only_goes_up():
    assert max_drawdown([100, 101, 105, 110]) == 0


def test_daily_returns():
    assert daily_returns([100, 110, 99]) == pytest.approx([0.10, -0.10])


def test_sharpe_is_zero_for_a_flat_line():
    assert sharpe_ratio([100, 100, 100, 100]) == 0.0


def test_sharpe_matches_a_hand_calculation():
    values = [100, 110, 99, 108.9]           # returns +10%, -10%, +10%
    r = [0.10, -0.10, 0.10]
    mean = sum(r) / 3
    std = math.sqrt(sum((x - mean) ** 2 for x in r) / 2)  # sample std
    assert sharpe_ratio(values) == pytest.approx(mean / std * math.sqrt(365))


def test_smoother_ride_scores_a_higher_sharpe():
    """Two strategies end at about the same place; the steadier one should win."""
    steady = [100 * 1.01 ** i for i in range(11)]          # +1% every day
    bumpy = [100]
    for i in range(10):
        bumpy.append(bumpy[-1] * (1.05 if i % 2 == 0 else 0.97))
    assert sharpe_ratio(steady) > sharpe_ratio(bumpy) > 0
