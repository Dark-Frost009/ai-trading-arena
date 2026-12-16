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
