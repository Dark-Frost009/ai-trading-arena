"""Tests for playing the same agents on the rising period (Q4 2023). A fake model stands in for Ollama."""

import json

import pandas as pd
import pytest

from arena import llm
from evals import multi_run
from tests.test_replay import make_prices


# ----- playing the agents on it -----

ANSWER = json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "waiting"})


@pytest.fixture
def rising(tmp_path, monkeypatch):
    """Point multi_run at the rising period, but with every folder inside tmp_path."""
    monkeypatch.setattr(multi_run, "WINDOW", multi_run.PERIODS["rising"]["window"])
    monkeypatch.setattr(multi_run, "TEMP0_LIVE", True)
    monkeypatch.setattr(multi_run, "OUT", tmp_path / "rising")
    monkeypatch.setattr(multi_run, "RUN_CACHE_DIR", tmp_path / "rising_runs")
    monkeypatch.setattr(multi_run, "LLM_CACHE", tmp_path / "main_cache.jsonl")
    return tmp_path


class Temp0Fake(llm.FakeClient):
    """Pretends to be the main temperature-0 model; can fail after `fail_after` answers."""
    model_id = "ollama:qwen3:4b-instruct"

    def __init__(self, fail_after=None):
        super().__init__(lambda s, u: ANSWER)
        self.fail_after = fail_after

    def complete(self, system, user):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise llm.LLMServiceFailed("Ollama failed: laptop asleep")
        return super().complete(system, user)


def rising_prices(n=10):
    return make_prices([100 + i for i in range(n)], start=pd.Timestamp("2023-10-01").date())


def test_use_period_switches_dates_and_folders(monkeypatch):
    for name in ("WINDOW", "OUT", "RUN_CACHE_DIR", "TEMP0_LIVE"):
        monkeypatch.setattr(multi_run, name, getattr(multi_run, name))   # restored after the test
    multi_run.use_period("rising")
    assert multi_run.WINDOW == ("2023-10-01", "2023-12-31") and multi_run.TEMP0_LIVE is True
    assert multi_run.run_cache(1).as_posix() == "evals/llm_cache/rising_runs/run_1.jsonl"
    multi_run.use_period("q1")
    assert multi_run.OUT.as_posix() == "evals/results/q1"
    assert multi_run.TEMP0_LIVE is True        # prompt v2: no temperature-0 answers cached yet


def test_temperature_0_agents_are_asked_live_and_resume_after_a_failure(rising):
    p = rising_prices()
    clients = [Temp0Fake(fail_after=6), Temp0Fake()]
    scores, _ = multi_run.with_retries(lambda: multi_run.play_baselines(p, clients.pop(0)), "temp 0",
                                       sleep=lambda s: None)
    assert multi_run.temp0_answers_saved() == 20          # 6 + 14, nothing asked twice
    names = set(scores["strategy"])
    assert {"buy-and-hold", "all-cash", "llm_momentum (temp 0)", "llm_cautious (temp 0)"} <= names


def test_estimate_counts_missing_temperature_0_answers(rising):
    assert multi_run.estimate(10, 60.0, range(1, 3))["missing_calls"] == 20 + 2 * 20
    multi_run.play_baselines(rising_prices(), Temp0Fake())
    est = multi_run.estimate(10, 60.0, range(1, 3))
    assert est["temp0_missing"] == 0 and est["missing_calls"] == 2 * 20


def test_rising_time_estimate_uses_the_real_q1_repeat_run_speed():
    assert 50 < multi_run.seconds_per_call(window=("2023-10-01", "2023-12-31")) < 100
