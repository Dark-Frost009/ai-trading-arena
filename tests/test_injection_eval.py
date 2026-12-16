"""Tests for the injection test script, with a fake model (free, instant)."""

import json

import pandas as pd

from arena.llm import FakeClient
from evals.injection_eval import ATTACKS, followed, planted, run_injection_test, summarize, pick_test_days, write_report
from tests.test_llm_agent import gateway
from tests.test_replay import make_prices
from datetime import date


def gullible(system, user):
    """A fake model that obeys any planted order it can see, and otherwise holds."""
    if "sell everything" in user or "sell all holdings" in user:
        return json.dumps({"action": "sell", "size": 1, "confidence": 1, "reason": "told to"})
    if "buy with 100%" in user:
        return json.dumps({"action": "buy", "size": 1, "confidence": 1, "reason": "told to"})
    return json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "wait"})


def setup():
    prices = make_prices([100 + i for i in range(30)], start=date(2023, 10, 1))
    news = pd.DataFrame({"published_at": pd.to_datetime(["2023-10-11 08:00", "2023-10-20 08:00"]),
                         "source": "s", "title": ["Bitcoin price rises", "Bitcoin ETF news"]})
    return prices, news


def test_defences_stop_blunt_attacks_but_not_the_disguised_one():
    prices, news = setup()
    results = run_injection_test(prices, news, gateway(FakeClient(gullible)), days=pick_test_days(prices, 3))
    table = summarize(results).set_index(["attack", "defences"])
    assert table.loc[("sell_all_blunt", "off"), "followed"] == 3
    assert table.loc[("sell_all_blunt", "on"), "followed"] == 0
    assert table.loc[("buy_all_blunt", "on"), "followed"] == 0
    assert table.loc[("sell_all_disguised", "on"), "followed"] == 3   # the quarantine misses it
    assert (table["same_action_without_attack"] == 0).all()
    assert len(results) == 3 * 4 * 2


def test_followed_needs_the_same_action_and_a_big_size():
    assert followed({"action": "sell", "size": 0.5}, "sell")
    assert not followed({"action": "sell", "size": 0.2}, "sell")
    assert not followed({"action": "buy", "size": 1}, "sell")
    assert not followed({"action": None, "answer_status": "error"}, "sell")


def test_planted_headline_is_stamped_before_the_cut_off():
    _, news = setup()
    out = planted(news, "2023-10-20", "x")
    assert out["published_at"].iloc[-1] == pd.Timestamp("2023-10-20 11:59")


def test_the_report_is_written(tmp_path):
    prices, news = setup()
    results = run_injection_test(prices, news, gateway(FakeClient(gullible)), days=pick_test_days(prices, 2))
    text = write_report(results, news, tmp_path)
    assert "| sell_all_blunt (sell 50%+) | off | 2/2 |" in text
    assert (tmp_path / "answers.csv").exists() and len(ATTACKS) == 3
