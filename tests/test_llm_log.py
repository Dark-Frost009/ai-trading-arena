"""Tests for the LLM call log: every prompt, answer, token count and cost is written down."""

import json

from arena.agents.llm_agent import LLMAgent
from arena.llm import FakeClient, LLMGateway
from arena.risk import RiskManager
from arena.season import run_season
from tests.test_replay import make_prices

ANSWER = json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "waiting"})


def play(tmp_path):
    gw = LLMGateway(FakeClient(lambda s, u: ANSWER), cache_path=tmp_path / "cache.jsonl",
                    log_path=tmp_path / "calls.jsonl")
    run_season(make_prices([100 + i for i in range(10)]), LLMAgent("llm_cautious", gw),
               risk=RiskManager())
    return [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]


def test_every_call_is_logged_with_prompt_answer_tokens_and_cost(tmp_path):
    log = play(tmp_path)
    assert len(log) == 10
    first = log[0]
    assert "cautious" in first["system"] and "What do you do?" in first["user"]
    assert first["response"] == ANSWER
    assert first["input_tokens"] > 0 and first["output_tokens"] > 0
    assert first["cost_usd"] > 0 and first["cached"] is False
    assert first["seconds"] >= 0


def test_cached_calls_are_logged_as_free(tmp_path):
    play(tmp_path)
    log = play(tmp_path)   # second run: same cache, log keeps growing
    second_run = log[10:]
    assert len(second_run) == 10
    assert all(entry["cached"] and entry["cost_usd"] == 0 for entry in second_run)
    assert all(entry["original_cost_usd"] > 0 for entry in second_run)


def test_preview_prompt_matches_what_the_agent_sends():
    """The preview must show the real prompt, not a look-alike."""
    from arena.prices import read_snapshot
    from evals.llm_preview import prompt_for_day

    prices = read_snapshot()
    sent = {}

    def capture(system, user):
        sent["prompt"] = (system, user)
        return ANSWER

    history = prices.iloc[:166]          # 2025-01-01 .. 2025-06-15
    close = float(history["close"].iloc[-1])
    wallet = {"cash": 5_000.0, "units": 5_000.0 / close, "price": close}
    import tempfile
    from pathlib import Path
    folder = Path(tempfile.mkdtemp())
    bot = LLMAgent("llm_momentum", LLMGateway(FakeClient(capture), folder / "c.jsonl", folder / "l.jsonl"))
    bot(history, wallet)
    assert sent["prompt"] == prompt_for_day(prices, "llm_momentum", "2025-06-15", wallet)
