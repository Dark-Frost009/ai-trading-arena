"""Tests for the rule-based Cautious agent."""

import pytest

from arena.agents.rule_cautious import rule_cautious as cautious, volatility
from arena.risk import RiskManager
from arena.season import run_season
from tests.test_replay import make_prices
from tests.test_season import fingerprint

NO_BTC = {"cash": 1_000.0, "units": 0.0, "price": 100.0}
SOME_BTC = {"cash": 500.0, "units": 5.0, "price": 100.0}


def calm(n=15):
    """Prices that rise 0.5% a day: tiny, steady moves (volatility close to 0)."""
    return [100 * 1.005 ** i for i in range(n)]


def wild(n=15):
    """Prices that jump +5%, -5%, +5%, ...: big swings (volatility about 5%)."""
    closes = [100.0]
    for i in range(n - 1):
        closes.append(closes[-1] * (1.05 if i % 2 == 0 else 0.95))
    return closes


def test_volatility_of_steady_prices_is_zero():
    assert volatility(make_prices(calm())) == pytest.approx(0, abs=1e-9)


def test_volatility_of_swinging_prices_is_about_five_percent():
    assert volatility(make_prices(wild())) == pytest.approx(0.05, abs=0.005)


def test_volatility_uses_only_the_last_14_days():
    old = wild(30)                                            # wild long ago...
    closes = old + [old[-1] * 1.005 ** i for i in range(1, 16)]  # ...calm in the last 15 days
    assert volatility(make_prices(closes)) < 0.01


def test_holds_until_it_has_enough_days():
    assert cautious(make_prices(calm(14)), NO_BTC)["action"] == "hold"


def test_buys_half_when_calm():
    answer = cautious(make_prices(calm()), NO_BTC)
    assert answer["action"] == "buy" and answer["size"] == 0.5


def test_does_not_buy_more_when_already_holding():
    assert cautious(make_prices(calm()), SOME_BTC)["action"] == "hold"


def test_sells_everything_when_wild():
    answer = cautious(make_prices(wild()), SOME_BTC)
    assert answer["action"] == "sell" and answer["size"] == 1.0


def test_does_not_buy_when_wild():
    assert cautious(make_prices(wild()), NO_BTC)["action"] == "hold"


def test_holds_in_the_buffer_zone():
    # Swings of about 2.5%: not calm, not wild.
    closes = [100.0]
    for i in range(14):
        closes.append(closes[-1] * (1.025 if i % 2 == 0 else 0.975))
    assert cautious(make_prices(closes), NO_BTC)["action"] == "hold"
    assert cautious(make_prices(closes), SOME_BTC)["action"] == "hold"


def test_answer_has_the_structured_fields():
    answer = cautious(make_prices(calm(20)), NO_BTC)
    assert set(answer) == {"action", "size", "confidence", "reason"}
    assert 0 <= answer["confidence"] <= 1


def test_cautious_decisions_are_identical_when_the_future_is_deleted():
    prices = make_prices(calm(20) + wild(20) + calm(20))

    def run(p):
        log = []
        def recorder(h, w):
            answer = cautious(h, w)
            log.append((fingerprint(h), fingerprint(w), answer))
            return answer
        run_season(p, recorder, risk=RiskManager())
        return log

    full = run(prices)
    for d in range(0, len(prices), 5):
        assert run(prices.iloc[: d + 1])[d] == full[d]
