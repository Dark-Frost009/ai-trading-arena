"""Tests for the LLM traders. They use FakeClient, so they cost nothing and need no API key."""

import json
import tempfile
from pathlib import Path

import pytest

from arena.agents.llm_agent import LLMAgent, parse_answer, render_view
from arena.llm import DECISION_SCHEMA, FakeClient, LLMGateway, cost_usd
from arena.risk import RiskManager
from arena.season import run_season
from tests.test_replay import make_prices
from tests.test_season import fingerprint

WALLET = {"cash": 600.0, "units": 4.0, "price": 100.0}


def gateway(client):
    """A gateway with a fresh, empty cache file in a temporary folder."""
    folder = Path(tempfile.mkdtemp())
    return LLMGateway(client, cache_path=folder / "cache.jsonl", log_path=folder / "calls.jsonl")


def always(answer: dict):
    return FakeClient(lambda system, user: json.dumps(answer))


def agent(name="llm_momentum", answer=None):
    answer = answer or {"action": "buy", "size": 0.5, "confidence": 0.7, "reason": "uptrend"}
    return LLMAgent(name, gateway(always(answer)))


# ---------- what the LLM is shown ----------

def test_view_hides_real_dates_asset_name_and_price_level():
    prices = make_prices([50_000 + 10 * i for i in range(40)])
    text = render_view(prices, WALLET)
    assert "2025" not in text and "BTC" not in text and "Bitcoin" not in text
    assert "50," not in text and "50000" not in text   # real price level is hidden
    assert "| 100.00 |" in text or text.count("100.") > 0


def test_view_shows_only_the_last_30_days_and_today_is_day_0():
    text = render_view(make_prices([100 + i for i in range(40)]), WALLET)
    rows = [line for line in text.splitlines() if " | " in line and not line.startswith("day")]
    assert len(rows) == 30
    assert rows[0].startswith("-29 |") and rows[-1].startswith("0 |")


def test_view_shows_the_wallet_as_percentages():
    text = render_view(make_prices([100] * 5), WALLET)   # 600 cash + 400 in the asset
    assert "60% cash, 40% in the asset" in text


def test_same_shape_at_a_different_price_level_gives_the_same_prompt():
    """Rescaling means the LLM can't tell 2025 BTC from any other series with the same shape."""
    small = make_prices([100 + i for i in range(20)])
    big = small.copy()
    big[["open", "high", "low", "close"]] *= 873.0
    big["volume"] *= 5.0
    a, b = render_view(small, WALLET), render_view(big, WALLET)
    assert a == b


def test_prompt_is_identical_when_the_future_is_deleted():
    prices = make_prices([100 + (i * 37) % 23 for i in range(50)])
    prompts = {}

    def recorder(system, user):
        prompts.setdefault("run", []).append(user)
        return json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "x"})

    def run(p):
        prompts["run"] = []
        bot = LLMAgent("llm_cautious", gateway(FakeClient(recorder)))
        run_season(p, bot, risk=RiskManager())
        return list(prompts["run"])

    full = run(prices)
    for d in range(0, len(prices), 7):
        assert run(prices.iloc[: d + 1])[d] == full[d]


# ---------- reading the answer ----------

def test_good_json_becomes_a_decision():
    result = run_season(make_prices([100] * 4), agent(), risk=RiskManager())
    first = result.decisions.iloc[0]
    assert (first["asked_action"], first["asked_size"], first["confidence"]) == ("buy", 0.5, 0.7)
    assert first["reason"] == "uptrend"


@pytest.mark.parametrize("text", ["I think you should buy!", "", "[1, 2]", '{"action": "moon"}'])
def test_bad_answers_become_logged_holds(text):
    bot = LLMAgent("llm_momentum", gateway(FakeClient(lambda s, u: text)))
    result = run_season(make_prices([100] * 3), bot, risk=RiskManager())
    assert result.portfolio.trades == []
    assert result.decisions["risk_note"].str.startswith("bad answer").all()


def test_size_sent_as_text_still_works():
    bot = agent(answer={"action": "buy", "size": "0.5", "confidence": "0.9", "reason": "x"})
    result = run_season(make_prices([100] * 3), bot, risk=RiskManager())
    assert result.portfolio.trades[0].action == "buy"


def test_risk_manager_still_applies_to_llm_agents():
    bot = agent(answer={"action": "buy", "size": 1.0, "confidence": 1.0, "reason": "all in"})
    result = run_season(make_prices([100] * 4), bot, risk=RiskManager(max_position=0.75))
    assert result.decisions.iloc[0]["approved_size"] == pytest.approx(0.75)


def test_parse_answer_never_raises():
    assert parse_answer(None)["action"] is None
    assert parse_answer("{not json")["action"] is None


def test_the_two_styles_are_different_and_unknown_names_are_refused():
    m = LLMAgent("llm_momentum", gateway(always({})))
    c = LLMAgent("llm_cautious", gateway(always({})))
    assert m.system != c.system and "momentum" in m.system and "cautious" in c.system
    with pytest.raises(ValueError):
        LLMAgent("llm_yolo", gateway(always({})))


def test_schema_and_cost():
    assert set(DECISION_SCHEMA["required"]) == {"action", "size", "confidence", "reason"}
    assert cost_usd(1_000_000, 0) == pytest.approx(0.10)
    assert cost_usd(0, 1_000_000) == pytest.approx(0.50)
