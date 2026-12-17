"""Tests for approval mode (arena/approval.py and the approver in arena/season.py).

The promises:
1. "no" means no trade.        2. "yes" never breaks a risk limit.
3. The loss limit can't be vetoed.   4. Without a human, nothing changes.
5. The human only sees today's data, never the future."""

import pandas as pd
import pytest

from arena.approval import TerminalApprover, always_no, always_yes, describe, needs_approval
from arena.risk import NoLimits, RiskManager, is_forced_by_rules
from arena.season import run_season
from tests.test_replay import make_prices

UP_DOWN = [100.0, 105.0, 98.0, 110.0, 104.0, 112.0, 108.0, 115.0]


def flip_flop(history, wallet):
    """Buys on even days and sells on odd days: lots of trades to approve."""
    if len(history) % 2:
        return {"action": "buy", "size": 1.0, "reason": "even day"}
    return {"action": "sell", "size": 1.0, "reason": "odd day"}


class Recorder:
    """An approver that writes down every request it gets, then answers `answer`."""

    def __init__(self, answer=True):
        self.answer = answer
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.answer


def test_no_means_no_trade():
    result = run_season(make_prices(UP_DOWN), flip_flop, risk=RiskManager(), approver=always_no)
    assert result.portfolio.trades == []
    rejected = result.decisions[result.decisions["human"] == "rejected"]
    assert len(rejected) > 0
    assert set(rejected["approved_action"]) == {"hold"}
    # Every buy was asked about (there is always cash); sells with no Bitcoin do nothing anyway.
    assert set(result.decisions.iloc[:-1].loc[lambda d: d["asked_action"] == "buy", "human"]) == {"rejected"}


def test_always_yes_gives_exactly_the_same_season_as_no_human():
    plain = run_season(make_prices(UP_DOWN), flip_flop, risk=RiskManager())
    approved = run_season(make_prices(UP_DOWN), flip_flop, risk=RiskManager(), approver=always_yes)
    assert approved.equity["value"].tolist() == plain.equity["value"].tolist()
    assert len(approved.portfolio.trades) == len(plain.portfolio.trades)
    assert "human" not in plain.decisions.columns  # the old logs keep their columns


def test_the_human_only_sees_trades_the_risk_manager_already_allowed():
    """A buy of 100% is shrunk to the 75% position limit BEFORE the human is asked,
    so saying yes can't break the limit."""
    asker = Recorder(answer=True)
    result = run_season(make_prices(UP_DOWN), flip_flop, risk=RiskManager(max_position=0.75), approver=asker)
    first_buy = asker.requests[0]
    assert first_buy["decision"] == {"action": "buy", "size": pytest.approx(0.75)}
    assert "position limit" in first_buy["risk_note"]
    buys = result.decisions[result.decisions["approved_action"] == "buy"]
    assert (buys["approved_size"] <= 0.75 + 1e-9).all()


def test_a_forced_sell_from_the_loss_limit_cannot_be_vetoed():
    crash = [100.0, 100.0, 100.0, 60.0, 55.0, 55.0]  # -40%: the 20% loss limit must fire

    def buy_once(history, wallet):
        return {"action": "buy", "size": 1.0} if len(history) == 1 else {"action": "hold", "size": 0.0}

    # This person approves the buy but would say no to any sell.
    asker = Recorder()
    asker.answer = None
    approve_buys_only = lambda r: asker(r) or r["decision"]["action"] == "buy"
    result = run_season(make_prices(crash), buy_once, risk=RiskManager(), approver=approve_buys_only)

    forced = result.decisions[result.decisions["risk_note"].str.startswith("loss limit:")]
    assert len(forced) == 1
    assert forced["human"].iloc[0] == "forced by loss limit"
    assert forced["approved_action"].iloc[0] == "sell"
    assert [t.action for t in result.portfolio.trades][:2] == ["buy", "sell"]
    assert all(r["decision"]["action"] == "buy" for r in asker.requests)  # never asked about the sell


def test_holds_and_the_last_day_are_never_sent_for_approval():
    asker = Recorder()
    prices = make_prices(UP_DOWN)
    run_season(prices, lambda h, w: {"action": "hold", "size": 0.0}, risk=RiskManager(), approver=asker)
    assert asker.requests == []
    asker = Recorder()
    run_season(prices, flip_flop, risk=NoLimits(), approver=asker)
    last_day = pd.Timestamp(prices["date"].iloc[-1])
    assert all(r["date"] != last_day for r in asker.requests)


def test_only_a_real_true_counts_as_yes():
    for answer in ("yes", 1, None, "True"):
        result = run_season(make_prices(UP_DOWN), flip_flop, risk=RiskManager(), approver=Recorder(answer))
        assert result.portfolio.trades == [], answer


def test_no_lookahead_the_human_sees_only_todays_close():
    asker = Recorder()
    prices = make_prices(UP_DOWN)
    run_season(prices, flip_flop, risk=NoLimits(), approver=asker)
    closes = dict(zip(pd.to_datetime(prices["date"]), prices["close"]))
    for r in asker.requests:
        assert r["wallet"]["price"] == closes[r["date"]]
        assert set(r) == {"date", "agent", "decision", "reason", "risk_note", "wallet"}  # no price history


def test_needs_approval():
    assert needs_approval({"action": "buy", "size": 0.5}, "")
    assert needs_approval({"action": "buy", "size": 0.2}, "position limit: buy shrunk from 0.50 to 0.20")
    assert not needs_approval({"action": "hold", "size": 0.0}, "")
    assert not needs_approval({"action": "sell", "size": 0.0}, "")
    assert not needs_approval({"action": "sell", "size": 1.0}, "loss limit: down 21.0% from peak, selling everything")
    no_btc = {"cash": 100.0, "units": 0.0, "price": 10.0}
    assert not needs_approval({"action": "sell", "size": 1.0}, "", no_btc)
    assert needs_approval({"action": "buy", "size": 1.0}, "", no_btc)
    assert is_forced_by_rules("loss limit: down 20.0% from peak")
    assert not is_forced_by_rules("loss limit cooldown: buying blocked for 3 more days")


# ---------- the terminal approver ----------

REQUEST = {"date": pd.Timestamp("2023-11-13"), "agent": "llm_news",
           "decision": {"action": "sell", "size": 0.7}, "reason": "Price declined.", "risk_note": "",
           "wallet": {"cash": 1_000.0, "units": 0.2, "price": 36_462.93}}


def typing(*answers):
    answers = list(answers)

    def ask(prompt):
        if not answers:
            raise EOFError
        return answers.pop(0)
    return ask


def test_terminal_yes_and_no():
    assert TerminalApprover(ask=typing("y"), show=lambda s: None)(REQUEST) is True
    assert TerminalApprover(ask=typing(" YES "), show=lambda s: None)(REQUEST) is True
    assert TerminalApprover(ask=typing("n"), show=lambda s: None)(REQUEST) is False


def test_terminal_asks_again_on_anything_else():
    shown = []
    assert TerminalApprover(ask=typing("maybe", "", "y"), show=shown.append)(REQUEST) is True
    assert shown.count("Please type y or n.") == 2


def test_terminal_says_no_when_the_input_ends():
    assert TerminalApprover(ask=typing(), show=lambda s: None)(REQUEST) is False


def test_the_card_shows_the_trade_in_dollars_and_says_fake_money():
    card = describe(REQUEST)
    assert "SELL 70% of the Bitcoin (about $5,104.81)" in card  # 0.2 * 0.7 * 36,462.93
    assert "Price declined." in card
    assert "Fake money only" in card
    assert "2023-11-13" in card
