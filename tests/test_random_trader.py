"""Tests for the random trader baseline."""

from arena.agents.random_trader import SEEDS, make_random_trader
from arena.risk import RiskManager
from arena.season import run_season
from tests.test_replay import make_prices

WALLET = {"cash": 1_000.0, "units": 0.0, "price": 100.0}


def answers(seed, days=200):
    trader = make_random_trader(seed)
    prices = make_prices([100.0] * 2)
    return [trader(prices, WALLET) for _ in range(days)]


def test_same_seed_gives_the_same_answers():
    assert answers(3) == answers(3)


def test_different_seeds_give_different_answers():
    assert answers(3) != answers(4)


def test_trades_on_about_one_day_in_ten():
    trades = [a for a in answers(0, days=2_000) if a["action"] != "hold"]
    assert 150 < len(trades) < 250


def test_sizes_are_between_10_and_100_percent():
    sizes = [a["size"] for a in answers(1, days=2_000) if a["action"] != "hold"]
    assert min(sizes) >= 0.1 and max(sizes) <= 1.0


def test_twenty_fixed_seeds():
    assert SEEDS == list(range(20))


def test_random_trader_ignores_prices():
    """It never reads the history, so it cannot use future data either."""
    a = make_random_trader(5)
    b = make_random_trader(5)
    cheap, pricey = make_prices([1.0] * 3), make_prices([1e6] * 3)
    assert [a(cheap, WALLET) for _ in range(50)] == [b(pricey, WALLET) for _ in range(50)]


def test_runs_a_full_season_under_the_risk_manager():
    result = run_season(make_prices([100 + i for i in range(60)]), make_random_trader(0),
                        risk=RiskManager())
    assert len(result.decisions) == 60
