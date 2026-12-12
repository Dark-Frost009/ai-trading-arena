"""Tests for the rule-based Momentum agent."""

from arena.agents.rule_momentum import rule_momentum as momentum
from arena.risk import RiskManager
from arena.season import run_season
from tests.test_replay import make_prices
from tests.test_season import fingerprint

NO_BTC = {"cash": 1_000.0, "units": 0.0, "price": 100.0}
SOME_BTC = {"cash": 0.0, "units": 10.0, "price": 100.0}


def history(closes):
    return make_prices(closes)


def test_holds_until_it_has_enough_days():
    answer = momentum(history([100 + i for i in range(19)]), NO_BTC)
    assert answer["action"] == "hold"


def test_buys_in_an_uptrend():
    answer = momentum(history([100 + i for i in range(20)]), NO_BTC)
    assert answer["action"] == "buy" and answer["size"] == 1.0


def test_does_not_buy_again_when_already_holding():
    assert momentum(history([100 + i for i in range(20)]), SOME_BTC)["action"] == "hold"


def test_sells_in_a_downtrend():
    answer = momentum(history([200 - i for i in range(20)]), SOME_BTC)
    assert answer["action"] == "sell" and answer["size"] == 1.0


def test_does_nothing_in_a_downtrend_with_no_btc():
    assert momentum(history([200 - i for i in range(20)]), NO_BTC)["action"] == "hold"


def test_uses_only_the_last_20_days():
    # A huge old price 25 days ago must not change today's average.
    closes = [10_000] + [100] * 5 + [100 + i for i in range(20)]
    assert momentum(history(closes), NO_BTC)["action"] == "buy"


def test_answer_has_the_structured_fields():
    answer = momentum(history([100 + i for i in range(25)]), NO_BTC)
    assert set(answer) == {"action", "size", "confidence", "reason"}
    assert 0 <= answer["confidence"] <= 1
    assert "average" in answer["reason"]


def test_full_season_with_risk_manager_runs_and_trades():
    closes = [100] * 20 + [100 + 3 * i for i in range(20)] + [160 - 4 * i for i in range(20)]
    result = run_season(make_prices(closes), momentum, risk=RiskManager())
    actions = [t.action for t in result.portfolio.trades]
    assert actions[0] == "buy" and actions[-1] == "sell"


def test_momentum_decisions_are_identical_when_the_future_is_deleted():
    closes = [100 + (i * 37) % 23 + (i // 7) * 5 for i in range(60)]
    prices = make_prices(closes)

    def run(p):
        log = []
        def recorder(h, w):
            answer = momentum(h, w)
            log.append((fingerprint(h), fingerprint(w), answer))
            return answer
        run_season(p, recorder, risk=RiskManager())
        return log

    full = run(prices)
    for d in range(0, len(prices), 5):
        assert run(prices.iloc[: d + 1])[d] == full[d]
