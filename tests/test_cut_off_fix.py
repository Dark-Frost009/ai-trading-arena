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
    saved = [json.loads(x) for x in (tmp_path / "c.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [llm.prompt_version(e) for e in saved] == ["v2", "v1"]
    assert len({e["key"] for e in saved}) == 2          # different prompt -> different cache key
    logged = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["prompt_version"] for e in logged] == ["v2", "v1"]


def test_old_answers_without_a_version_count_as_v1():
    assert llm.prompt_version({"agent": "llm_cautious"}) == "v1"


def test_the_2025_season_lineup_still_uses_v1():
    from evals.first_season import llm_lineup
    gw = LLMGateway(FakeClient(lambda s, u: ANSWER), "unused.jsonl", "unused.jsonl")
    assert {agent.version for _, agent, _ in llm_lineup(gw)} == {"v1"}


# ---- Step 3: retry once, then count as "error" (never a silent hold) ----

from arena.agents.llm_agent import answer_problem  # noqa: E402
from arena.risk import RiskManager  # noqa: E402
from arena.season import run_season  # noqa: E402

CUT_OFF = '{"action": "hold", "confidence": 0.9, "reason": "I hold. I hold. I hold. I'
GOOD = json.dumps({"action": "buy", "size": 0.25, "confidence": 0.6, "reason": "Uptrend."})


def scripted(*answers):
    """A fake model that gives these answers in order (and repeats the last one)."""
    queue = list(answers)
    return FakeClient(lambda s, u: queue.pop(0) if len(queue) > 1 else queue[0])


def test_answer_problem_names_what_is_wrong():
    assert answer_problem(GOOD) is None
    assert answer_problem(CUT_OFF) == "not valid JSON"
    assert answer_problem(GOOD, done_reason="length") == "cut off at the token limit"
    assert answer_problem('["buy"]') == "not a JSON object"
    assert answer_problem('{"action": "buy", "confidence": 1, "reason": "x"}') == "missing size"
    assert answer_problem('{"action": "buy", "size": 2, "confidence": 1, "reason": "x"}').startswith("Size must")
    assert answer_problem('{"action": "nap", "size": 0, "confidence": 1, "reason": "x"}').startswith("Unknown action")
    assert answer_problem('{"action": "hold", "size": 0, "confidence": 1, "reason": " "}') == "empty reason"


def play(client, tmp_path, version="v2", days=3):
    gw = LLMGateway(client, tmp_path / "c.jsonl", tmp_path / "l.jsonl")
    result = run_season(make_prices([100 + i for i in range(days)]),
                        LLMAgent("llm_cautious", gw, version=version), risk=RiskManager())
    return result.decisions, gw


def test_a_good_first_answer_is_ok_and_asked_once(tmp_path):
    client = scripted(GOOD)
    decisions, _ = play(client, tmp_path)
    assert list(decisions["answer_status"]) == ["ok"] * 3
    assert client.calls == 3


def test_a_cut_off_answer_is_asked_again_once_with_a_note(tmp_path):
    seen = []
    queue = [CUT_OFF, GOOD]

    def answer(system, user):
        seen.append(user)
        return queue.pop(0) if queue else GOOD

    decisions, _ = play(FakeClient(answer), tmp_path, days=1)
    assert list(decisions["answer_status"]) == ["retried"]
    assert decisions["approved_action"].iloc[0] == "buy"        # the retried answer is used
    assert len(seen) == 2
    assert "could not be used (not valid JSON)" in seen[1]
    logged = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e.get("retry") for e in logged] == [None, 1]


def test_two_bad_answers_are_an_error_not_a_hold(tmp_path):
    client = scripted(CUT_OFF)
    decisions, _ = play(client, tmp_path, days=2)
    assert list(decisions["answer_status"]) == ["error", "error"]
    assert client.calls == 4                                    # one retry per day, no more
    # No trade happens (the risk manager holds), but the log says why, and the
    # status says error, so results can count it separately from a real hold.
    assert list(decisions["approved_action"]) == ["hold", "hold"]
    assert decisions["asked_action"].isna().all()
    assert decisions["reason"].str.startswith("LLM error (not valid JSON; after retry: not valid JSON)").all()


def test_retries_are_cached_too_so_a_rerun_is_free(tmp_path):
    play(scripted(CUT_OFF, GOOD), tmp_path, days=1)
    again = scripted("never asked")
    decisions, gw = play(again, tmp_path, days=1)
    assert again.calls == 0 and gw.cache_hits == 2
    assert list(decisions["answer_status"]) == ["retried"]


def test_v1_never_retries_but_still_marks_errors(tmp_path):
    client = scripted(CUT_OFF)
    decisions, _ = play(client, tmp_path, version="v1", days=2)
    assert client.calls == 2
    assert list(decisions["answer_status"]) == ["error", "error"]


def test_rule_agents_and_baselines_are_always_ok():
    from evals.first_season import play_season
    _, _, _, decisions, _ = play_season(make_prices([100 + i for i in range(40)]))
    assert set(decisions["answer_status"]) == {"ok"}
