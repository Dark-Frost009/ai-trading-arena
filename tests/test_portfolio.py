"""Tests for the fake-money portfolio."""

import pytest

from arena.portfolio import Portfolio


def test_starts_with_all_cash_and_no_btc():
    p = Portfolio(starting_cash=10_000)
    assert p.cash == 10_000
    assert p.units == 0
    assert p.value(price=50_000) == 10_000
    assert p.trades == []


def test_buy_takes_the_fee_out_of_the_amount_spent():
    p = Portfolio(starting_cash=10_000, fee_rate=0.001)
    p.buy(price=50_000, spend=1_000)
    assert p.cash == pytest.approx(9_000)
    assert p.units == pytest.approx(999 / 50_000)  # $1 fee, $999 buys BTC
    assert p.fees_paid == pytest.approx(1.0)


def test_sell_takes_the_fee_out_of_the_money_received():
    p = Portfolio(starting_cash=10_000, fee_rate=0.001)
    p.buy(price=50_000, spend=10_000)
    units = p.units
    p.sell(price=60_000, units=units)
    money_in = units * 60_000
    assert p.units == 0
    assert p.cash == pytest.approx(money_in * 0.999)


def test_value_moves_with_the_price():
    p = Portfolio(starting_cash=10_000, fee_rate=0.0)  # no fees, easy maths
    p.buy(price=100, spend=10_000)                      # 100 BTC
    assert p.value(price=110) == pytest.approx(11_000)  # +10%
    assert p.value(price=90) == pytest.approx(9_000)    # -10%


def test_round_trip_at_the_same_price_loses_only_fees():
    """Buying and selling at the same price should cost exactly the two fees."""
    p = Portfolio(starting_cash=10_000, fee_rate=0.001)
    p.buy(price=50_000, spend=10_000)
    p.sell_all(price=50_000)
    assert p.cash == pytest.approx(10_000 - p.fees_paid)
    assert p.cash < 10_000


def test_money_is_never_created_from_nothing():
    """With zero fees, cash + BTC value is the same right before and after any trade."""
    p = Portfolio(starting_cash=10_000, fee_rate=0.0)
    for price, spend in [(100, 3_000), (120, 2_000), (80, 5_000)]:
        before = p.value(price)
        p.buy(price=price, spend=spend)
        assert p.value(price) == pytest.approx(before)


# ---------- the portfolio refuses impossible trades ----------

def test_cannot_spend_more_cash_than_you_have():
    p = Portfolio(starting_cash=1_000)
    with pytest.raises(ValueError):
        p.buy(price=50_000, spend=1_001)
    assert p.cash == 1_000 and p.trades == []  # nothing changed


def test_cannot_sell_btc_you_do_not_own():
    """No "short selling": selling something you have not bought."""
    p = Portfolio(starting_cash=1_000)
    with pytest.raises(ValueError):
        p.sell(price=50_000, units=0.01)


def test_cannot_sell_more_btc_than_you_own():
    p = Portfolio(starting_cash=1_000)
    p.buy(price=100, spend=500)
    with pytest.raises(ValueError):
        p.sell(price=100, units=p.units * 2)


@pytest.mark.parametrize("bad", [0, -5, float("nan")])
def test_rejects_zero_negative_or_broken_numbers(bad):
    p = Portfolio(starting_cash=1_000)
    with pytest.raises(ValueError):
        p.buy(price=bad, spend=100)
    with pytest.raises(ValueError):
        p.buy(price=100, spend=bad)
    with pytest.raises(ValueError):
        p.value(price=bad)


def test_rejects_bad_setup():
    with pytest.raises(ValueError):
        Portfolio(starting_cash=0)
    with pytest.raises(ValueError):
        Portfolio(fee_rate=1.5)


def test_cash_and_btc_never_go_negative_after_spending_everything():
    p = Portfolio(starting_cash=1_000)
    p.buy(price=333.33, spend=p.cash)
    assert p.cash == 0
    p.sell_all(price=333.33)
    assert p.units == 0
    assert p.cash > 0


# ---------- trade log ----------

def test_every_trade_is_logged():
    p = Portfolio(starting_cash=1_000)
    p.buy(price=100, spend=500, date="2025-01-01")
    p.sell(price=110, units=1, date="2025-01-02")
    assert [t.action for t in p.trades] == ["buy", "sell"]
    assert p.trades[0].date == "2025-01-01"
    assert p.trades[1].cash_after == pytest.approx(p.cash)
    assert sum(t.fee for t in p.trades) == pytest.approx(p.fees_paid)


def test_sell_all_with_nothing_does_nothing():
    p = Portfolio(starting_cash=1_000)
    assert p.sell_all(price=100) is None
    assert p.trades == []
