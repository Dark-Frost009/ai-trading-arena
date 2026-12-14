"""Tests for the Q1 repeat runs: separate answers per run, resume after a failure, and the
time estimate. A fake model stands in for Ollama, so nothing slow or paid is called."""

import json

import pandas as pd
import pytest

from arena import llm
from evals import multi_run
from tests.test_replay import make_prices

ANSWER = json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "waiting"})


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(multi_run, "OUT", tmp_path / "q1")
    monkeypatch.setattr(multi_run, "RUN_CACHE_DIR", tmp_path / "q1_runs")
    monkeypatch.setattr(multi_run, "TEMP0_LIVE", False)   # these tests count repeat-run calls only
    return tmp_path


class FlakyClient(llm.FakeClient):
    """Answers normally, but fails like a sleeping laptop after `fail_after` calls."""

    def __init__(self, fail_after=None, model_id="fake"):
        super().__init__(lambda s, u: ANSWER)
        self.fail_after = fail_after
        self.model_id = model_id

    def complete(self, system, user):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise llm.LLMServiceFailed("Ollama failed: connection reset (laptop asleep?)")
        return super().complete(system, user)


def test_window_is_q1_2025():
    p = multi_run.window_prices(multi_run.load_verified_prices())
    assert len(p) == 90
    assert str(p["date"].iloc[0].date()) == "2025-01-01" and str(p["date"].iloc[-1].date()) == "2025-03-31"


def test_a_run_saves_its_own_answers_and_never_reads_the_main_cache(folders):
    prices = make_prices([100 + i for i in range(10)])
    client = FlakyClient(model_id="ollama:qwen3:4b-instruct")   # same id as the main cache
    multi_run.play_run(prices, 1, client)
    assert client.calls == 20                                   # every answer asked fresh
    assert multi_run.answers_saved(multi_run.run_cache(1)) == 20
    assert multi_run.is_finished(1)
    summary = json.loads((multi_run.run_dir(1) / "llm_summary.json").read_text(encoding="utf-8"))
    assert summary["answers"] == 20 and summary["cut_off_by_agent"]["llm_cautious"]["cut_off"] == 0
    assert summary["answer_status_by_agent"]["llm_cautious"] == {"ok": 10, "retried": 0, "error": 0}


def test_a_stopped_run_resumes_without_asking_anything_twice(folders):
    prices = make_prices([100 + i for i in range(10)])
    clients = [FlakyClient(fail_after=7), FlakyClient()]   # first try dies after 7 answers
    waits = []
    table = multi_run.play_run_with_retries(prices, 2, lambda n: clients.pop(0), wait=60, sleep=waits.append)
    assert waits == [60]
    assert multi_run.answers_saved(multi_run.run_cache(2)) == 20   # 7 + 13, no repeats
    assert list(table["strategy"]) == ["llm_momentum", "llm_cautious"]


def test_gives_up_after_the_last_try_and_the_run_stays_unfinished(folders):
    prices = make_prices([100 + i for i in range(10)])
    with pytest.raises(llm.LLMServiceFailed):
        multi_run.play_run_with_retries(prices, 3, lambda n: FlakyClient(fail_after=0),
                                        retries=2, sleep=lambda s: None)
    assert not multi_run.is_finished(3)


def test_estimate_counts_only_missing_calls(folders):
    prices = make_prices([100 + i for i in range(10)])
    assert multi_run.estimate(10, 60.0)["missing_calls"] == 3 * 20
    multi_run.play_run(prices, 1, FlakyClient())                  # run 1 finished
    with pytest.raises(llm.LLMServiceFailed):
        multi_run.play_run(prices, 2, FlakyClient(fail_after=5))  # run 2 has 5 answers saved
    est = multi_run.estimate(10, 60.0)
    assert est["missing_calls"] == 15 + 20   # run 2: 15 left, run 3: all 20, run 1: none
    assert est["hours"] == round(35 * 60 / 3600, 1)


def test_seconds_per_call_comes_from_the_real_saved_answers():
    assert 30 < multi_run.seconds_per_call() < 120


def test_repeat_runs_use_temperature_and_their_own_seed():
    c1, c2 = multi_run.ollama_client(1), multi_run.ollama_client(2)
    assert (c1.temperature, c1.seed, c2.seed) == (0.7, 1, 2)
    assert len({c1.model_id, c2.model_id, llm.OllamaClient("qwen3:4b-instruct").model_id}) == 3
    assert llm.OllamaClient("qwen3:4b-instruct").model_id == "ollama:qwen3:4b-instruct"  # main cache still matches


def test_temperature_0_agents_replay_q1_from_the_main_cache_for_free(folders, monkeypatch):
    monkeypatch.setattr(multi_run, "PROMPT_VERSION", "v1")   # the answers cached before the fix
    prices = multi_run.window_prices(multi_run.load_verified_prices())
    scores, per_seed = multi_run.play_baselines(prices)   # CacheOnlyClient: would fail on any model call
    s = scores.set_index("strategy")["total_return_%"]
    assert s["buy-and-hold"] == -12.90
    assert s["llm_momentum (temp 0)"] == -7.30 and s["llm_cautious (temp 0)"] == -1.63
    assert len(per_seed) == 20


def test_cache_only_client_never_calls_a_model():
    with pytest.raises(llm.LLMServiceFailed, match="never calls"):
        llm.CacheOnlyClient("x").complete("s", "u")


def test_estimate_for_fewer_runs(folders):
    assert multi_run.estimate(90, 58.7, range(1, 3))["missing_calls"] == 2 * 180
    assert multi_run.estimate(90, 58.7, range(1, 3))["hours"] == 5.9


def test_real_rerun_estimate_after_the_fix(tmp_path, monkeypatch):
    """Before the re-run, prompt v2 had nothing cached: both quarters needed temperature 0 +
    2 runs, all live. (Uses a cache with only the old answers, so it stays true after the re-run.)"""
    old_only = tmp_path / "old_answers.jsonl"
    with open(multi_run.LLM_CACHE, encoding="utf-8") as src, open(old_only, "w", encoding="utf-8") as dst:
        dst.writelines(x for x in src if '"prompt_version": "v2"' not in x)
    monkeypatch.setattr(multi_run, "LLM_CACHE", old_only)
    total = 0
    for period, days in (("q1", 90), ("rising", 92)):
        for name in ("WINDOW", "OUT", "RUN_CACHE_DIR", "TEMP0_LIVE"):
            monkeypatch.setattr(multi_run, name, getattr(multi_run, name))
        multi_run.use_period(period)
        monkeypatch.setattr(multi_run, "OUT", tmp_path / period)
        monkeypatch.setattr(multi_run, "RUN_CACHE_DIR", tmp_path / f"{period}_runs")
        est = multi_run.estimate(days, 57.0, range(1, 3))
        assert est["temp0_missing"] == 2 * days
        total += est["missing_calls"]
    assert total == 3 * 2 * (90 + 92) == 1092


def test_only_llm_cautious_is_asked_and_momentum_replays_its_old_answers(folders, monkeypatch):
    """--agents llm_cautious: cautious is asked with the new prompt; momentum is not asked
    again but replays its before-fix temperature-0 answers from the cache, for free."""
    monkeypatch.setattr(multi_run, "AGENTS", ("llm_cautious",))
    # Work on a copy of the main cache, so the fake answers never touch the real one.
    import shutil
    cache = folders / "llm_answers.jsonl"
    shutil.copy(multi_run.LLM_CACHE, cache)
    monkeypatch.setattr(multi_run, "LLM_CACHE", cache)
    real_size = multi_run.LLM_CACHE.stat().st_size
    prices = multi_run.window_prices(multi_run.load_verified_prices())
    answer = json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "Calm."})
    client = llm.FakeClient(lambda s, u: answer)
    client.model_id = "fake-temp0"
    scores, _ = multi_run.play_baselines(prices, client)
    s = scores.set_index("strategy")["total_return_%"]
    assert client.calls == 90                                   # only llm_cautious was asked
    assert s["llm_cautious (temp 0)"] == 0.0                    # the fake always holds
    assert s["llm_momentum (temp 0, old prompt)"] == -7.30      # same as before the fix
    assert "llm_momentum (temp 0)" not in s.index
    saved = pd.read_csv(multi_run.OUT / "temp0_decisions.csv")
    assert set(saved["strategy"]) == {"llm_cautious"} and set(saved["answer_status"]) == {"ok"}
    assert multi_run.estimate(90, 52.0, range(1, 1))["missing_calls"] == 0   # TEMP0_LIVE off here
    assert cache.stat().st_size > real_size                     # new answers went to the copy
