"""The data check must fail loudly on broken price tables."""

from datetime import date

import numpy as np
import pytest

from arena.replay import ReplayEngine
from arena.validate import validate_prices
from tests.test_replay import make_prices


def test_a_good_table_passes():
    validate_prices(make_prices([100, 101, 102]), start=date(2025, 1, 1), end=date(2025, 1, 3))


def test_missing_day_is_caught():
    prices = make_prices([100, 101, 102, 103]).drop(index=2)  # Jan 3 removed
    with pytest.raises(ValueError, match="Missing days after: 2025-01-02"):
        validate_prices(prices)


def test_duplicate_day_is_caught():
    prices = make_prices([100, 101])
    prices.loc[1, "date"] = prices.loc[0, "date"]
    with pytest.raises(ValueError, match="more than once"):
        validate_prices(prices)


@pytest.mark.parametrize("bad", [0.0, -5.0, np.nan])
@pytest.mark.parametrize("column", ["open", "high", "low", "close"])
def test_zero_negative_or_blank_prices_are_caught(column, bad):
    prices = make_prices([100, 101, 102])
    prices.loc[1, column] = bad
    with pytest.raises(ValueError):
        validate_prices(prices)


def test_high_below_close_is_caught():
    prices = make_prices([100, 101, 102])
    prices.loc[1, "high"] = 50.0
    with pytest.raises(ValueError, match="High/low"):
        validate_prices(prices)


def test_wrong_date_range_is_caught():
    with pytest.raises(ValueError, match="expected 2025-12-31"):
        validate_prices(make_prices([100, 101]), start=date(2025, 1, 1), end=date(2025, 12, 31))


def test_replay_engine_refuses_a_table_with_a_gap():
    prices = make_prices([100, 101, 102, 103]).drop(index=1)
    with pytest.raises(ValueError, match="Missing days"):
        ReplayEngine(prices)
