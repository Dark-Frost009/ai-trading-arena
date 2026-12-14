"""Every answer records when it was written and why the model stopped, so cut-off answers
(the model hit the length limit before finishing its JSON) can be counted."""

import json
import types
from datetime import datetime, timezone
from pathlib import Path

import requests

from arena.llm import FakeClient, LLMGateway, OllamaClient, count_cut_off, was_cut_off
from evals.cut_off_count import count_file


def ollama_post(done_reason, eval_count):
    def post(url, json=None, timeout=None):
        data = {"message": {"content": '{"action": "hold", "size": 0, "confid'},
                "prompt_eval_count": 800, "eval_count": eval_count, "done_reason": done_reason}
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)
    return post


def test_ollama_reply_keeps_done_reason(monkeypatch):
    monkeypatch.setattr(requests, "post", ollama_post("length", 300))
    assert OllamaClient("qwen3:4b-instruct").complete("s", "u").done_reason == "length"


def test_cache_and_log_save_timestamp_and_done_reason(monkeypatch, tmp_path):
    monkeypatch.setattr(requests, "post", ollama_post("length", 300))
    gw = LLMGateway(OllamaClient("qwen3:4b-instruct"), tmp_path / "c.jsonl", tmp_path / "l.jsonl")
    gw.ask("llm_cautious", "2025-01-01", "sys", "usr")
    gw.ask("llm_cautious", "2025-01-01", "sys", "usr")   # second time: from the cache
    cache = [json.loads(x) for x in (tmp_path / "c.jsonl").read_text(encoding="utf-8").splitlines()]
    log = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text(encoding="utf-8").splitlines()]
    assert cache[0]["done_reason"] == "length"
    written = datetime.fromisoformat(cache[0]["answered_at"])
    assert written.tzinfo is not None and abs((datetime.now(timezone.utc) - written).total_seconds()) < 60
    assert [e["cut_off"] for e in log] == [True, True]
    assert log[1]["cached"] and log[1]["answered_at"] == cache[0]["answered_at"]  # original time kept


def test_finished_answers_are_not_cut_off(tmp_path):
    gw = LLMGateway(FakeClient(lambda s, u: "{}"), tmp_path / "c.jsonl", tmp_path / "l.jsonl")
    gw.ask("llm_momentum", "2025-01-01", "sys", "usr")
    entry = json.loads((tmp_path / "l.jsonl").read_text(encoding="utf-8"))
    assert entry["done_reason"] == "stop" and entry["cut_off"] is False


def test_old_answers_without_done_reason_use_the_token_count():
    assert was_cut_off({"output_tokens": 300}) is True
    assert was_cut_off({"output_tokens": 63}) is False
    assert was_cut_off({"output_tokens": 300, "done_reason": "stop"}) is False  # the real reason wins
    assert was_cut_off({"output_tokens": 12, "done_reason": "max_tokens"}) is True  # paid API's name


def test_count_cut_off():
    entries = [{"done_reason": "length"}, {"done_reason": "stop"}, {"output_tokens": 300}, {"output_tokens": 5}]
    assert count_cut_off(entries) == {"answers": 4, "cut_off": 2, "cut_off_inferred_from_tokens": 1}


def test_real_2025_cache_has_70_cut_off_cautious_answers():
    entries = [json.loads(x) for x in Path("evals/llm_cache/llm_answers.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    # The cache also holds Q4 2023 answers and the prompt-v2 re-run answers now: keep only the 2025 season.
    season_2025 = [e for e in entries if e["day"].startswith("2025") and e.get("prompt_version", "v1") == "v1"]
    assert count_cut_off(e for e in season_2025 if e["agent"] == "llm_cautious")["cut_off"] == 70  # matches the README
    assert count_cut_off(e for e in season_2025 if e["agent"] == "llm_momentum")["cut_off"] == 0


def test_diagnosis_shows_why_answers_were_cut_off(tmp_path):
    from evals.cut_off_count import describe, examples
    f = tmp_path / "answers.jsonl"
    rows = [{"agent": "llm_cautious", "day": "2025-01-21 00:00:00", "output_tokens": 300, "done_reason": "length",
             "response": '{"action": "hold", "reason": "I hold. I hold. I hold'},
            {"agent": "llm_cautious", "day": "2025-01-22 00:00:00", "output_tokens": 70, "done_reason": "stop",
             "response": '{"action": "hold", "size": 0, "confidence": 0.9, "reason": "calm"}'}]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    assert describe(f) == ["llm_cautious: 1 of 2 answers cut off; done_reason {'length': 1, 'stop': 1}; "
                           "cut-off answers used [300] output tokens; finished answers used at most 70 (average 70)"]
    assert "I hold. I hold" in examples(f, 2)[0] and len(examples(f, 2)) == 1
