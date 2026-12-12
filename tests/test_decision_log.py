"""Tests for the decision log, crash handling and checks on confidence and size."""

import pytest

from arena.risk import RiskManager
from arena.season import normalize_decision, run_season
from tests.test_replay import make_prices


def test_every_day_is_logged_with_what_was_asked_and_approved():
    def agent(h, w):
        return {"action": "buy", "size": 1.0, "confidence": 0.8, "reason": "testing"}

    result = run_season(make_prices([100] * 5), agent, risk=RiskManager(max_position=0.5))
    log = result.decisions
    assert len(log) == 5
    first = log.iloc[0]
    assert (first["asked_action"], first["asked_size"]) == ("buy", 1.0)
    assert (first["approved_action"], first["approved_size"]) == ("buy", 0.5)
    assert first["confidence"] == 0.8 and first["reason"] == "testing"
    assert first["risk_note"].startswith("position limit")


def test_an_agent_crash_becomes_a_logged_hold():
    def flaky(h, w):
        if len(h) == 3:
            raise RuntimeError("model timed out")
        return {"action": "hold"}

    result = run_season(make_prices([100] * 5), flaky, risk=RiskManager())
    day3 = result.decisions.iloc[2]
    assert day3["approved_action"] == "hold"
    assert "agent crashed: RuntimeError: model timed out" in day3["reason"]
    assert len(result.decisions) == 5   # the season carried on


@pytest.mark.parametrize("raw", [
    {"action": "buy"},                                   # buy with no size
    {"action": "sell"},                                  # sell with no size
    {"action": "buy", "size": 0.5, "confidence": 1.7},   # confidence above 1
    {"action": "buy", "size": 0.5, "confidence": "very"},
    {"action": "buy", "size": 0.5, "confidence": True},
])
def test_missing_size_and_bad_confidence_are_refused(raw):
    with pytest.raises(ValueError):
        normalize_decision(raw)


def test_missing_size_with_a_risk_manager_is_a_logged_hold():
    result = run_season(make_prices([100] * 3), lambda h, w: {"action": "buy"}, risk=RiskManager())
    assert result.portfolio.trades == []
    assert result.decisions["risk_note"].str.contains("needs a size").all()


def test_confidence_and_reason_are_kept_when_valid():
    clean = normalize_decision({"action": "hold", "confidence": "0.3", "reason": "calm"})
    assert clean == {"action": "hold", "size": 0.0, "confidence": 0.3, "reason": "calm"}
