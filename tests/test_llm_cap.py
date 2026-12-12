"""Tests for the hard call cap and the spend-approval gate."""

import json

import pytest

from arena.agents.llm_agent import LLMAgent
from arena.llm import (MAX_CALLS_PER_RUN, CallCapReached, FakeClient, LLMGateway, NoSpendClient,
                       SpendNotApproved, estimate_cost)
from arena.risk import RiskManager
from arena.season import StopSeason, run_season
from evals.first_season import llm_lineup, play_season
from tests.test_replay import make_prices

ANSWER = json.dumps({"action": "buy", "size": 0.5, "confidence": 0.6, "reason": "x"})
PRICES = make_prices([100 + i for i in range(30)])


def gw(tmp_path, client, max_calls=MAX_CALLS_PER_RUN):
    return LLMGateway(client, tmp_path / "cache.jsonl", tmp_path / "calls.jsonl", max_calls=max_calls)


def test_cap_stops_the_season_instead_of_becoming_holds(tmp_path):
    client = FakeClient(lambda s, u: ANSWER)
    gateway = gw(tmp_path, client, max_calls=10)
    with pytest.raises(CallCapReached):
        run_season(PRICES, LLMAgent("llm_momentum", gateway), risk=RiskManager())
    assert client.calls == 10 and gateway.paid_calls == 10   # not one call more


def test_cached_answers_do_not_count_toward_the_cap(tmp_path):
    run_season(PRICES, LLMAgent("llm_momentum", gw(tmp_path, FakeClient(lambda s, u: ANSWER))),
               risk=RiskManager())
    gateway = gw(tmp_path, FakeClient(lambda s, u: ANSWER), max_calls=0)   # cap of zero
    run_season(PRICES, LLMAgent("llm_momentum", gateway), risk=RiskManager())  # all cached: fine
    assert gateway.cache_hits == 30


def test_no_spend_client_stops_before_any_paid_call(tmp_path):
    gateway = gw(tmp_path, NoSpendClient("anthropic:claude-haiku-5-5"))
    with pytest.raises(SpendNotApproved):
        run_season(PRICES, LLMAgent("llm_cautious", gateway), risk=RiskManager())
    assert gateway.paid_calls == 0 and gateway.cost_this_run == 0


def test_stop_season_is_never_swallowed_as_a_hold():
    def stopper(h, w):
        raise StopSeason("stop now")
    with pytest.raises(StopSeason):
        run_season(PRICES, stopper, risk=RiskManager())


def test_cap_covers_a_full_season_with_a_little_room():
    assert 2 * 365 <= MAX_CALLS_PER_RUN <= 2 * 365 * 1.2


def test_estimate():
    assert estimate_cost(730, 900, 60) == pytest.approx(730 * (900 * 0.10 + 60 * 0.50) / 1e6)


def test_llm_agents_play_under_the_risk_manager_in_the_season(tmp_path):
    lineup = llm_lineup(gw(tmp_path, FakeClient(lambda s, u: ANSWER)))
    assert [(name, referee) for name, _, referee in lineup] == [
        ("llm_momentum", RiskManager), ("llm_cautious", RiskManager)]
    scores, _, _, decisions, _ = play_season(PRICES, seeds=[0], extra_lineup=lineup)
    assert {"llm_momentum", "llm_cautious"} <= set(scores["strategy"])
    assert (decisions.groupby("strategy").size() == 30).all()


def test_real_client_sends_a_cheap_schema_checked_request(monkeypatch):
    """Checks the request the real client builds, without any network call or API key."""
    import types

    import anthropic

    from arena.llm import ANTHROPIC_MODEL, DECISION_SCHEMA, AnthropicClient

    sent = {}

    class FakeMessages:
        def create(self, **kwargs):
            sent.update(kwargs)
            usage = types.SimpleNamespace(input_tokens=800, output_tokens=40)
            block = types.SimpleNamespace(type="text", text=ANSWER)
            return types.SimpleNamespace(stop_reason="end_turn", content=[block], usage=usage)

    monkeypatch.setattr(anthropic, "Anthropic", lambda: types.SimpleNamespace(messages=FakeMessages()))
    reply = AnthropicClient().complete("system text", "user text")
    assert reply.text == ANSWER and (reply.input_tokens, reply.output_tokens) == (800, 40)
    assert sent["model"] == ANTHROPIC_MODEL == "claude-haiku-5-5"
    assert sent["output_config"]["format"]["schema"] == DECISION_SCHEMA
    assert sent["output_config"]["effort"] == "low"
    assert sent["max_tokens"] <= 400
    assert "temperature" not in sent   # current models reject sampling settings


def test_an_api_failure_stops_the_season_instead_of_becoming_a_hold(monkeypatch, tmp_path):
    """Bad key, no internet or a rate limit must never look like an agent that chose to hold."""
    import types

    import anthropic
    import httpx2

    from arena.llm import AnthropicClient, LLMServiceFailed

    class BrokenMessages:
        def create(self, **kwargs):
            raise anthropic.APIConnectionError(request=httpx2.Request("POST", "https://example.invalid"))

    monkeypatch.setattr(anthropic, "Anthropic", lambda: types.SimpleNamespace(messages=BrokenMessages()))
    gateway = gw(tmp_path, AnthropicClient())
    with pytest.raises(LLMServiceFailed):
        run_season(PRICES, LLMAgent("llm_momentum", gateway), risk=RiskManager())
    assert gateway.paid_calls == 0


def test_a_missing_api_key_stops_the_season_too(monkeypatch, tmp_path):
    """With no key, the SDK raises a TypeError, not an APIError. It must still stop the run."""
    import types

    import anthropic

    from arena.llm import AnthropicClient, LLMServiceFailed

    class NoKeyMessages:
        def create(self, **kwargs):
            raise TypeError("Could not resolve authentication method")

    monkeypatch.setattr(anthropic, "Anthropic", lambda: types.SimpleNamespace(messages=NoKeyMessages()))
    gateway = gw(tmp_path, AnthropicClient())
    with pytest.raises(LLMServiceFailed):
        run_season(PRICES, LLMAgent("llm_cautious", gateway), risk=RiskManager())
