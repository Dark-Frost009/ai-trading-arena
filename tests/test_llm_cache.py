"""Tests for the LLM response cache: a re-run must cost $0 and give identical numbers."""

import json

from arena.agents.llm_agent import LLMAgent
from arena.llm import FakeClient, LLMGateway
from arena.risk import RiskManager
from arena.season import run_season
from tests.test_replay import make_prices

PRICES = make_prices([100 + (i * 37) % 23 for i in range(40)])


def changing_client():
    """A fake LLM whose answers change on every call, like a real one can."""
    counter = {"n": 0}

    def answer(system, user):
        counter["n"] += 1
        action = ["buy", "sell", "hold"][counter["n"] % 3]
        return json.dumps({"action": action, "size": 0.5, "confidence": 0.5, "reason": str(counter["n"])})

    return FakeClient(answer)


def play(cache_path, client):
    gw = LLMGateway(client, cache_path=cache_path, log_path=cache_path.with_name("calls.jsonl"))
    result = run_season(PRICES, LLMAgent("llm_momentum", gw), risk=RiskManager())
    return result, gw


def test_second_run_makes_no_calls_and_gives_identical_results(tmp_path):
    cache = tmp_path / "cache.jsonl"
    first, gw1 = play(cache, changing_client())
    second_client = changing_client()
    second, gw2 = play(cache, second_client)
    assert gw1.paid_calls == 40 and gw1.cost_this_run > 0
    assert second_client.calls == 0 and gw2.paid_calls == 0 and gw2.cost_this_run == 0
    assert gw2.cache_hits == 40
    assert second.equity.equals(first.equity)
    assert second.decisions.equals(first.decisions)


def test_cache_key_changes_with_agent_day_or_prompt():
    k = LLMGateway.key("llm_momentum", "2025-01-05", "prompt")
    assert k != LLMGateway.key("llm_cautious", "2025-01-05", "prompt")
    assert k != LLMGateway.key("llm_momentum", "2025-01-06", "prompt")
    assert k != LLMGateway.key("llm_momentum", "2025-01-05", "prompt!")
    assert k == LLMGateway.key("llm_momentum", "2025-01-05", "prompt")


def test_changing_the_prompt_means_new_calls(tmp_path):
    cache = tmp_path / "cache.jsonl"
    play(cache, changing_client())
    gw = LLMGateway(changing_client(), cache_path=cache, log_path=cache.with_name("calls.jsonl"))
    bot = LLMAgent("llm_momentum", gw)
    bot.system += " Be brief."   # a different prompt must not reuse old answers
    run_season(PRICES, bot, risk=RiskManager())
    assert gw.paid_calls == 40 and gw.cache_hits == 0


def test_each_cache_line_records_tokens_and_cost(tmp_path):
    cache = tmp_path / "cache.jsonl"
    play(cache, changing_client())
    lines = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 40
    assert {"key", "agent", "day", "response", "input_tokens", "output_tokens", "cost_usd"} <= set(lines[0])
