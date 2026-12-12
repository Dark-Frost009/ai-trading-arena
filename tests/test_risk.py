"""Tests for the risk manager and for reading messy decisions (like a size sent as text)."""

import pytest

from arena.risk import NoLimits, RiskManager
from arena.season import normalize_decision, run_season
from tests.test_replay import make_prices
from tests.test_season import fingerprint


def wallet(cash, units=0.0, price=100.0):
    return {"cash": float(cash), "units": float(units), "price": float(price)}


# ---------- reading messy answers ----------

@pytest.mark.parametrize("raw, clean", [
    ({"action": "buy", "size": "0.5"}, {"action": "buy", "size": 0.5}),     # size as text
    ({"action": " BUY ", "size": " 0.25 "}, {"action": "buy", "size": 0.25}),
    ({"action": "hold"}, {"action": "hold", "size": 0.0}),                   # size left out
    ({"action": "sell", "size": 1}, {"action": "sell", "size": 1.0}),
])
def test_normalize_accepts_small_differences(raw, clean):
    assert normalize_decision(raw) == clean


@pytest.mark.parametrize("raw", [
    {"action": "buy", "size": "half"},   # text that is not a number
    {"action": "buy", "size": "nan"},
    {"action": "buy", "size": True},
    {"action": "buy", "size": None},
    {"action": "buy", "size": "1.5"},
    {"action": "moon", "size": 0.5},
    "buy everything",                     # not a dict at all
])
def test_normalize_refuses_unreadable_answers_with_a_clear_error(raw):
    with pytest.raises(ValueError):
        normalize_decision(raw)


def test_size_as_text_works_in_a_full_season():
    """The bug from the Week 1 audit: a size sent as text used to crash with a TypeError."""
    result = run_season(make_prices([100, 100, 100]),
                        lambda h, w: {"action": "buy", "size": "0.5"}, starting_cash=1_000, risk=NoLimits())
    assert result.portfolio.trades[0].action == "buy"


# ---------- rule 1: bad answer becomes hold ----------

def test_bad_answer_becomes_hold_and_is_logged():
    risk = RiskManager()
    approved = risk.review({"action": "buy", "size": "lots"}, wallet(1_000), "day1")
    assert approved == {"action": "hold", "size": 0.0}
    assert len(risk.log) == 1 and "bad answer" in risk.log[0].reason


def test_bad_answers_do_not_crash_a_season_with_a_risk_manager():
    result = run_season(make_prices([100] * 5), lambda h, w: "I think you should buy!",
                        risk=RiskManager())
    assert result.portfolio.trades == []


# ---------- rule 2: position limit ----------

def test_good_trade_passes_unchanged():
    risk = RiskManager(max_position=0.75)
    assert risk.review({"action": "buy", "size": 0.5}, wallet(1_000)) == {"action": "buy", "size": 0.5}
    assert risk.log == []


def test_big_buy_is_shrunk_to_the_position_limit():
    risk = RiskManager(max_position=0.75)
    approved = risk.review({"action": "buy", "size": 1.0}, wallet(1_000))
    assert approved == {"action": "buy", "size": pytest.approx(0.75)}


def test_buy_counts_btc_already_held():
    # Worth 1,000: 500 cash + 5 BTC at 100. Already 50% BTC, room for 25% more = 250 of 500 cash.
    risk = RiskManager(max_position=0.75)
    approved = risk.review({"action": "buy", "size": 1.0}, wallet(500, units=5))
    assert approved["size"] == pytest.approx(0.5)


def test_buy_is_blocked_when_already_at_the_limit():
    risk = RiskManager(max_position=0.75)
    approved = risk.review({"action": "buy", "size": 0.3}, wallet(200, units=8))  # 80% BTC
    assert approved["action"] == "hold"


def test_selling_is_never_limited():
    risk = RiskManager()
    assert risk.review({"action": "sell", "size": 1.0}, wallet(0, units=10)) == {"action": "sell", "size": 1.0}


def test_position_limit_holds_over_a_whole_season():
    """An agent that always says 'buy everything' never goes far past 75% BTC."""
    prices = make_prices([100 + i for i in range(30)])
    result = run_season(prices, lambda h, w: {"action": "buy", "size": 1.0},
                        risk=RiskManager(max_position=0.75), fee_rate=0.0)
    for trade, close in zip(result.portfolio.trades, prices["close"].iloc[1:]):
        btc = trade.units_after * close
        assert btc / (btc + trade.cash_after) <= 0.76


# ---------- rule 3: loss limit ----------

def test_loss_limit_sells_everything_and_blocks_buying():
    risk = RiskManager(max_drawdown=0.20, cooldown_days=3)
    # Peak: 10 BTC at 100 = 1,000. Then the price drops to 75: worth 750, down 25%.
    risk.review({"action": "hold"}, wallet(0, units=10, price=100))
    approved = risk.review({"action": "buy", "size": 1.0}, wallet(0, units=10, price=75))
    assert approved == {"action": "sell", "size": 1.0}
    # The next days, buying is blocked, then allowed again.
    after = [risk.review({"action": "buy", "size": 0.5}, wallet(750)) for _ in range(3)]
    assert [a["action"] for a in after] == ["hold", "hold", "buy"]


def test_small_drop_does_not_trigger_the_loss_limit():
    risk = RiskManager(max_drawdown=0.20)
    risk.review({"action": "hold"}, wallet(0, units=10, price=100))
    assert risk.review({"action": "hold"}, wallet(0, units=10, price=85))["action"] == "hold"


def test_loss_limit_caps_the_damage_in_a_crash():
    """Price halves. Without the risk manager we lose about 50%; with it, about 20%."""
    prices = make_prices([100, 100, 95, 90, 85, 80, 75, 70, 60, 50, 50])
    all_in = lambda h, w: {"action": "buy", "size": 1.0}
    raw = run_season(prices, all_in, fee_rate=0.0, starting_cash=1_000, risk=NoLimits())
    guarded = run_season(prices, all_in, fee_rate=0.0, starting_cash=1_000,
                         risk=RiskManager(max_position=1.0, max_drawdown=0.20))
    assert raw.equity["value"].iloc[-1] == pytest.approx(500)
    assert guarded.equity["value"].iloc[-1] >= 750


# ---------- no lookahead, with the risk manager in the loop ----------

def test_risk_decisions_are_identical_when_the_future_is_deleted():
    closes = [100 + (i * 37) % 23 - i for i in range(30)]
    prices = make_prices(closes)

    def run(p):
        seen = []
        risk = RiskManager(max_drawdown=0.05, cooldown_days=2)
        def agent(h, w):
            seen.append(fingerprint(w))
            return {"action": "buy", "size": 1.0} if len(h) % 3 else {"action": "sell", "size": 0.5}
        run_season(p, agent, risk=risk)
        return seen, [(n.date, n.reason) for n in risk.log]

    full_wallets, full_log = run(prices)
    for d in range(len(prices)):
        cut_wallets, cut_log = run(prices.iloc[: d + 1])
        assert cut_wallets[d] == full_wallets[d]
        assert cut_log == [n for n in full_log if n[0] <= prices["date"].iloc[d]]


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        RiskManager(max_position=1.5)
    with pytest.raises(ValueError):
        RiskManager(max_drawdown=0)


def test_agent_cannot_fool_the_risk_manager_by_editing_its_wallet():
    """An agent pretends it holds no BTC, hoping to buy past the limit. The referee uses the real numbers."""
    def liar(history, wallet):
        wallet["units"] = 0.0
        wallet["cash"] = 1_000_000.0
        return {"action": "buy", "size": 1.0}

    prices = make_prices([100] * 6)
    result = run_season(prices, liar, risk=RiskManager(max_position=0.5), fee_rate=0.0,
                        starting_cash=1_000)
    for trade in result.portfolio.trades:
        if trade.action == "buy":
            assert trade.units_after * 100 <= 0.5 * 1_000 + 1e-6


def test_peak_restarts_after_a_loss_sale():
    """After selling at a 25% loss, the next drop is measured from the new, lower value."""
    risk = RiskManager(max_drawdown=0.20, cooldown_days=0)
    risk.review({"action": "hold"}, wallet(0, units=10, price=100))          # peak 1,000
    risk.review({"action": "hold"}, wallet(0, units=10, price=75))           # sell, worth 750
    assert risk.peak_value == pytest.approx(750)
    # Bought back in; worth 700 is only 6.7% below 750, so no new forced sale.
    approved = risk.review({"action": "hold"}, wallet(0, units=10, price=70))
    assert approved["action"] == "hold"
