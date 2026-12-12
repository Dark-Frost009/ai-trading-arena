"""Tests for the first-season script, on small fake prices (no real data needed)."""

from evals.first_season import LINEUP, play_season
from tests.test_replay import make_prices


def test_every_strategy_plays_the_same_days_with_the_same_cash():
    prices = make_prices([100 + (i * 37) % 23 for i in range(60)])
    scores, equity, risk_log, decisions, _ = play_season(prices, seeds=[0, 1])
    assert list(scores["strategy"]) == [name for name, _, _ in LINEUP] + ["random (mean of 2)"]
    assert (scores["start_value"] == 10_000).all()
    assert (equity.groupby("strategy").size() == 60).all()
    assert set(risk_log.columns) == {"strategy", "date", "asked", "approved", "reason"}


def test_buy_and_hold_never_goes_through_the_risk_manager():
    prices = make_prices([100 + i for i in range(40)])
    _, _, risk_log, _, _ = play_season(prices, seeds=[0, 1])
    assert "buy-and-hold" not in set(risk_log["strategy"])


def test_every_day_of_every_strategy_has_a_decision_row():
    prices = make_prices([100 + (i * 37) % 23 for i in range(60)])
    _, _, _, decisions, _ = play_season(prices, seeds=[0, 1])
    assert (decisions.groupby("strategy").size() == 60).all()
    momentum_rows = decisions[decisions["strategy"] == "rule_momentum"]
    assert momentum_rows["reason"].notna().all()        # the agent's reason is saved
    assert momentum_rows["confidence"].between(0, 1).all()
