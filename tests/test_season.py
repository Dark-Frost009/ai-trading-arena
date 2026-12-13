"""Tests for the season runner, next-day-open trading and the buy-and-hold baseline."""

import pandas as pd
import pytest

from arena.metrics import summarize
from arena.risk import NoLimits
from arena.season import buy_and_hold, run_season
from tests.test_replay import make_prices

# Opens differ from closes, so we can tell which price a trade really used.
CLOSES = [100.0, 120.0, 90.0, 150.0]
OPENS = [100.0, 110.0, 95.0, 140.0]


def test_buy_and_hold_with_no_fees():
    """Decide on day 1, buy at day 2's open (110), sell at the last close (150)."""
    result = run_season(make_prices(CLOSES, opens=OPENS), buy_and_hold,
                        starting_cash=1_000, fee_rate=0.0, risk=NoLimits())
    units = 1_000 / 110
    assert result.equity["value"].tolist() == pytest.approx(
        [1_000, units * 120, units * 90, units * 150])
    assert summarize(result)["total_return_%"] == round((150 / 110 - 1) * 100, 2)


def test_buy_and_hold_trades_twice_and_pays_two_fees():
    result = run_season(make_prices(CLOSES, opens=OPENS), buy_and_hold,
                        starting_cash=1_000, fee_rate=0.001, risk=NoLimits())
    p = result.portfolio
    assert [t.action for t in p.trades] == ["buy", "sell"]
    assert p.units == 0                              # ends in plain cash
    assert p.cash == pytest.approx(1_000 * 0.999 / 110 * 150 * 0.999)
    assert summarize(result)["num_trades"] == 2


def test_equity_has_one_row_per_day_and_starts_at_starting_cash():
    result = run_season(make_prices([100] * 7), buy_and_hold, starting_cash=1_000, risk=NoLimits())
    assert len(result.equity) == 7
    assert result.equity["value"].iloc[0] == 1_000  # nothing can be filled on day 1


# ---------- next-day-open timing ----------

def test_order_is_filled_at_the_next_days_open():
    closes = [100.0 + i for i in range(6)]
    opens = [50.0 + i for i in range(6)]   # very different, so a wrong fill is obvious
    prices = make_prices(closes, opens=opens)

    def buy_on_day_3(history, wallet):
        return {"action": "buy", "size": 1.0} if len(history) == 3 else {"action": "hold"}

    trade = run_season(prices, buy_on_day_3, risk=NoLimits()).portfolio.trades[0]
    assert trade.date == prices["date"].iloc[3]   # day 4
    assert trade.price == opens[3]                # day 4's open, not day 3's close


def test_last_days_decision_is_not_filled():
    """There is no tomorrow on the last day, so a buy then must not happen."""
    def buy_at_the_end(history, wallet):
        return {"action": "buy", "size": 1.0} if len(history) == 5 else {"action": "hold"}

    result = run_season(make_prices([100] * 5), buy_at_the_end, risk=NoLimits())
    assert result.portfolio.trades == []


# ---------- no lookahead inside the season loop ----------

def fingerprint(obj):
    """Turn whatever a strategy was given into text we can compare exactly."""
    if isinstance(obj, pd.DataFrame):
        return obj.to_csv()
    if isinstance(obj, dict):
        return {k: fingerprint(v) for k, v in sorted(obj.items())}
    return repr(obj)


def test_decisions_are_identical_when_the_future_is_deleted():
    """The truncation test for the whole loop.

    A strategy that really trades is run on the full season, then again on every
    shortened season that stops at day D. On day D it must be shown exactly the
    same things and make exactly the same decision. Any leak of future data into
    the history, the wallet or the fill prices would break this.
    """
    closes = [100 + (i * 37) % 23 for i in range(30)]
    opens = [99 + (i * 17) % 19 for i in range(30)]
    prices = make_prices(closes, opens=opens)

    def make_recorder(log):
        def trend(history, wallet):
            if len(history) >= 2 and history["close"].iloc[-1] > history["close"].iloc[-2]:
                decision = {"action": "buy", "size": 0.5}
            else:
                decision = {"action": "sell", "size": 0.5}
            log.append((fingerprint(history), fingerprint(wallet), decision))
            return decision
        return trend

    full_log = []
    run_season(prices, make_recorder(full_log), risk=NoLimits())
    for d in range(len(prices)):
        cut_log = []
        run_season(prices.iloc[: d + 1], make_recorder(cut_log), risk=NoLimits())
        assert cut_log[d] == full_log[d], f"day {d + 1} differs when the future is deleted"


def test_wallet_holds_only_three_plain_numbers():
    seen = []
    run_season(make_prices([100, 101, 102]), lambda h, w: seen.append(w) or {"action": "hold"}, risk=NoLimits())
    for wallet in seen:
        assert set(wallet) == {"cash", "units", "price"}
        assert all(type(v) is float for v in wallet.values())


def test_strategy_only_ever_sees_the_past():
    """A spy strategy writes down what it was shown each day; nothing may be from the future."""
    seen = []

    def spy(history, wallet):
        seen.append((history["date"].max(), len(history), wallet["price"]))
        return {"action": "hold"}

    prices = make_prices([100 + i for i in range(20)])
    run_season(prices, spy, risk=NoLimits())
    assert len(seen) == 20
    for day, (last_date, rows, price) in enumerate(seen):
        assert last_date == prices["date"].iloc[day]
        assert rows == day + 1
        assert price == prices["close"].iloc[day]   # today's price, not tomorrow's


def test_planted_future_spike_is_invisible_to_the_strategy():
    closes = [100.0] * 10
    closes[6] = 999_999.0  # day 7

    def cheater(history, wallet):
        # If it could see the spike early, it would buy the day before.
        if len(history) < 7:
            assert history["close"].max() < 999_999.0
            assert history["high"].max() < 999_999.0
        return {"action": "hold"}

    run_season(make_prices(closes), cheater, risk=NoLimits())


def test_strategy_cannot_change_the_real_portfolio():
    def vandal(history, wallet):
        wallet["cash"] = 1_000_000_000  # tries to give itself money
        return {"action": "hold"}

    result = run_season(make_prices([100, 100, 100]), vandal, starting_cash=1_000, risk=NoLimits())
    assert result.portfolio.cash == 1_000


# ---------- bad decisions are refused ----------

@pytest.mark.parametrize("decision", [
    {"action": "moon"},                     # not a real action
    {"action": "buy", "size": 1.5},         # more than 100% of cash
    {"action": "sell", "size": -0.2},       # negative size
])
def test_malformed_decisions_become_logged_holds(decision):
    """Every season has a referee now, and even NoLimits turns a broken answer into a hold."""
    result = run_season(make_prices([100, 101]), lambda h, w: decision, risk=NoLimits())
    assert result.portfolio.trades == []
    assert result.decisions["risk_note"].str.startswith("bad answer").all()


def test_a_season_without_a_referee_is_refused():
    with pytest.raises(TypeError):
        run_season(make_prices([100, 101]), lambda h, w: {"action": "hold"})
    with pytest.raises(TypeError):
        run_season(make_prices([100, 101]), lambda h, w: {"action": "hold"}, risk=None)


def test_selling_with_no_btc_is_simply_ignored():
    result = run_season(make_prices([100, 101, 102]), lambda h, w: {"action": "sell", "size": 1.0}, risk=NoLimits())
    assert result.portfolio.trades == []
    assert result.portfolio.cash == result.portfolio.starting_cash


def test_all_cash_never_trades_and_ends_at_exactly_its_starting_cash():
    from arena.risk import NoLimits
    from arena.season import all_cash
    result = run_season(make_prices([100 + (i * 7) % 13 for i in range(30)]), all_cash, risk=NoLimits())
    assert result.portfolio.trades == [] and result.portfolio.fees_paid == 0
    assert (result.equity["value"] == 10_000).all()
