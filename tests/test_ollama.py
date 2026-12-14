"""Tests for the free local model client (Ollama). No Ollama needed: the HTTP call is faked."""

import json
import types

import pytest
import requests

from arena.agents.llm_agent import LLMAgent
from arena.llm import OLLAMA_DECISION_SCHEMA, FakeClient, LLMGateway, LLMServiceFailed, OllamaClient
from arena.risk import RiskManager
from arena.season import run_season
from tests.test_replay import make_prices

ANSWER = json.dumps({"action": "hold", "size": 0, "confidence": 0.4, "reason": "flat"})


def fake_post(sent):
    def post(url, json=None, timeout=None):
        sent["url"], sent["body"] = url, json
        data = {"message": {"content": ANSWER}, "prompt_eval_count": 812, "eval_count": 25}
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)
    return post


def test_ollama_request_uses_temperature_0_seed_and_the_schema(monkeypatch):
    sent = {}
    monkeypatch.setattr(requests, "post", fake_post(sent))
    reply = OllamaClient("qwen3:4b-instruct").complete("sys", "usr")
    assert sent["url"] == "http://localhost:11434/api/chat"
    body = sent["body"]
    assert body["model"] == "qwen3:4b-instruct" and body["stream"] is False
    assert body["options"]["temperature"] == 0 and body["options"]["seed"] == 42
    assert body["format"] == OLLAMA_DECISION_SCHEMA
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert (reply.text, reply.input_tokens, reply.output_tokens) == (ANSWER, 812, 25)


def test_local_model_costs_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(requests, "post", fake_post({}))
    gw = LLMGateway(OllamaClient("qwen3:4b-instruct"), tmp_path / "c.jsonl", tmp_path / "l.jsonl")
    run_season(make_prices([100] * 5), LLMAgent("llm_cautious", gw), risk=RiskManager())
    assert gw.paid_calls == 5 and gw.cost_this_run == 0.0
    log = [json.loads(line) for line in (tmp_path / "l.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(entry["model"] == "ollama:qwen3:4b-instruct" for entry in log)


def test_ollama_not_running_stops_the_season(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("connection refused")
    monkeypatch.setattr(requests, "post", refuse)
    gw = LLMGateway(OllamaClient("qwen3:4b-instruct"), tmp_path / "c.jsonl", tmp_path / "l.jsonl")
    with pytest.raises(LLMServiceFailed):
        run_season(make_prices([100] * 5), LLMAgent("llm_momentum", gw), risk=RiskManager())


def test_answers_from_different_models_are_never_mixed_up_in_the_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(requests, "post", fake_post({}))
    cache, log = tmp_path / "c.jsonl", tmp_path / "l.jsonl"
    run_season(make_prices([100] * 5), LLMAgent("llm_momentum", LLMGateway(
        OllamaClient("qwen3:4b-instruct"), cache, log)), risk=RiskManager())
    other = LLMGateway(FakeClient(lambda s, u: ANSWER), cache, log)
    run_season(make_prices([100] * 5), LLMAgent("llm_momentum", other), risk=RiskManager())
    assert other.cache_hits == 0 and other.paid_calls == 5   # same prompts, different model
