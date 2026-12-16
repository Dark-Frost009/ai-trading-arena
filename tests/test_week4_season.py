"""Test the Week 4 season report with fake models (free, instant)."""

import json

import pandas as pd

from arena.agents.llm_agent import ChartAgent, NewsAgent
from arena.llm import FakeClient
from arena.metrics import summarize
from arena.risk import RiskManager
from arena.season import run_season
from evals.first_season import play_season
from evals.week4_season import write_report
from tests.test_llm_agent import gateway
from tests.test_replay import make_prices
from datetime import date

BUY = json.dumps({"action": "buy", "size": 0.3, "confidence": 0.6, "reason": "up"})


def test_report_has_every_strategy_and_the_honest_comparisons(tmp_path):
    prices = make_prices([100 + i for i in range(20)], start=date(2023, 10, 1))
    news = pd.DataFrame({"published_at": pd.to_datetime(["2023-10-02 08:00"]), "source": "s",
                         "title": ["Bitcoin price rises"]})
    scores, _, _, _, per_seed = play_season(prices)
    rows = []
    for name, agent in (("llm_news", NewsAgent(gateway(FakeClient(lambda s, u: BUY)), news)),
                        ("llm_chart", ChartAgent(gateway(FakeClient(lambda s, u: BUY))))):
        score = summarize(run_season(prices, agent, risk=RiskManager(), name=name))
        scores = pd.concat([scores, pd.DataFrame([score])], ignore_index=True)
        rows.append({"agent": name, "model": "fake", "return": score["total_return_%"], "beaten": 3,
                     "ok": 20, "retried": 0, "error": 0, "minutes": 1.0, "per_answer": 3.0})
    text = write_report(scores, per_seed, rows, [("2023-10-02", "x", "role-label")], 20, tmp_path)
    for name in ("buy-and-hold", "all-cash", "llm_news", "llm_chart", "random (mean of 20)"):
        assert f"| {name}" in text
    assert "| llm_news (fake) | no |" in text          # can't beat buy-and-hold with 30% buys
    assert "quarantined by the injection filter during the season: 1" in text
    assert (tmp_path / "scores.csv").exists()


def test_main_run_keeps_its_old_files_and_settings():
    from evals.week4_season import CACHE, OUT, run_settings
    s = run_settings(0)
    assert (s["cache"], s["out"], s["temperature"], s["seed"]) == (CACHE, OUT, 0, 42)


def test_each_repeat_run_has_its_own_files_temperature_and_seed():
    from evals.week4_season import CACHE, OUT, run_settings
    one, two = run_settings(1), run_settings(2)
    assert one["temperature"] == two["temperature"] == 0.7
    assert (one["seed"], two["seed"]) == (1, 2)
    assert len({one["cache"], two["cache"], CACHE}) == 3      # answers are never mixed
    assert len({one["out"], two["out"], OUT}) == 3


def test_repeat_run_answers_get_a_different_cache_key_from_the_main_run():
    from arena.llm import OllamaClient
    from evals.week4_season import run_settings
    s = run_settings(1)
    main, repeat = OllamaClient("m"), OllamaClient("m", temperature=s["temperature"], seed=s["seed"])
    assert main.model_id != repeat.model_id


def test_negative_run_number_is_refused():
    import pytest
    from evals.week4_season import run_settings
    with pytest.raises(ValueError):
        run_settings(-1)


def test_spread_summary_over_main_and_repeat_runs(tmp_path):
    from evals.week4_season import spread_report

    def scores(folder, news, chart):
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([
            {"strategy": "buy-and-hold", "total_return_%": 50.0, "num_trades": 2},
            {"strategy": "llm_news", "total_return_%": news, "num_trades": 10},
            {"strategy": "llm_chart", "total_return_%": chart, "num_trades": 20},
        ]).to_csv(folder / "scores.csv", index=False)

    scores(tmp_path, 10.0, 60.0)                 # run 0
    scores(tmp_path / "run_1", 20.0, 40.0)
    scores(tmp_path / "run_2", 30.0, 55.0)
    (tmp_path / "run_3").mkdir()                 # a run that never finished is skipped
    text = spread_report(tmp_path)
    assert "| llm_news | +10.00% | 2 | +10.00% | +30.00% | +20.00% | 10.00 pts | 0 of 3 |" in text
    assert "| llm_chart | +60.00% | 2 | +40.00% | +60.00% | +51.67% |" in text
    assert text.rstrip().endswith("| 2 of 3 |")
    spread = pd.read_csv(tmp_path / "spread.csv")
    assert len(spread) == 6 and sorted(spread["run"].unique()) == [0, 1, 2]
    assert (tmp_path / "spread.md").exists()
