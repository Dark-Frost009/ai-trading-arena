"""The cut-off fix (prompt v2): short reason, bigger token limit, length limit in the schema.

Before the fix, llm_cautious sometimes repeated itself inside "reason" until it hit the
300-token limit, and the half-written answer was silently turned into a hold."""

import json

from arena import llm
from arena.agents.llm_agent import (CURRENT_PROMPT, PROMPT_VERSIONS, REASON_MAX_WORDS, RULES_V1,
                                    LLMAgent)
from arena.llm import FakeClient, LLMGateway
from tests.test_replay import make_prices

ANSWER = json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "flat"})


def test_v1_prompt_is_unchanged_so_old_answers_still_replay():
    # A fingerprint of the original rules text. If this fails, every cached 2025 answer
    # becomes a cache miss: never edit v1, add a new version instead.
    import hashlib
    assert hashlib.sha256(RULES_V1.encode()).hexdigest()[:16] == "b9d43df5cbc3a84b"
    assert PROMPT_VERSIONS["v1"] is RULES_V1
    assert '"reason": one short sentence\n' in RULES_V1
    assert "25 words" not in RULES_V1


def test_v2_is_the_default_and_asks_for_a_short_reason():
    assert CURRENT_PROMPT == "v2" and REASON_MAX_WORDS == 25
    assert "at most 25 words" in PROMPT_VERSIONS["v2"]
    assert "Do not repeat yourself" in PROMPT_VERSIONS["v2"]


def test_ollama_gets_room_to_finish_and_a_length_limit_on_the_reason():
    assert llm.OLLAMA_MAX_ANSWER_TOKENS == 512          # was 300; finished answers used <= 197
    assert llm.LEGACY_MAX_ANSWER_TOKENS == 300          # old answers are still judged by the old limit
    reason = llm.OLLAMA_DECISION_SCHEMA["properties"]["reason"]
    assert reason["maxLength"] == llm.REASON_MAX_CHARS == 200
    assert list(llm.OLLAMA_DECISION_SCHEMA["properties"]) == ["action", "size", "confidence", "reason"]


def test_answers_are_saved_with_their_prompt_version(tmp_path):
    gw = LLMGateway(FakeClient(lambda s, u: ANSWER), tmp_path / "c.jsonl", tmp_path / "l.jsonl")
    prices = make_prices([100, 101, 102])
    LLMAgent("llm_cautious", gw)(prices, {"cash": 10_000.0, "units": 0.0, "price": 102.0})
    LLMAgent("llm_cautious", gw, version="v1")(prices, {"cash": 10_000.0, "units": 0.0, "price": 102.0})
    saved = [json.loads(x) for x in (tmp_path / "c.jsonl").read_text().splitlines()]
    assert [llm.prompt_version(e) for e in saved] == ["v2", "v1"]
    assert len({e["key"] for e in saved}) == 2          # different prompt -> different cache key
    logged = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert [e["prompt_version"] for e in logged] == ["v2", "v1"]


def test_old_answers_without_a_version_count_as_v1():
    assert llm.prompt_version({"agent": "llm_cautious"}) == "v1"


def test_the_2025_season_lineup_still_uses_v1():
    from evals.first_season import llm_lineup
    gw = LLMGateway(FakeClient(lambda s, u: ANSWER), "unused.jsonl", "unused.jsonl")
    assert {agent.version for _, agent, _ in llm_lineup(gw)} == {"v1"}
