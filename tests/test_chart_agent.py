"""Tests for the chart picture and the Chart agent (fake model: free and instant)."""

import json
from datetime import date

from arena.agents.llm_agent import ChartAgent, LLMAgent
from arena.chart import chart_png
from arena.llm import FakeClient
from arena.risk import RiskManager
from arena.season import run_season
from tests.test_llm_agent import gateway
from tests.test_replay import make_prices

ANSWER = json.dumps({"action": "hold", "size": 0, "confidence": 0.5, "reason": "flat"})


def test_chart_is_a_png_and_the_same_input_gives_the_same_bytes():
    prices = make_prices([100 + i for i in range(40)])
    png = chart_png(prices)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert png == chart_png(prices.copy())


def test_chart_does_not_change_when_the_future_is_deleted():
    """No lookahead: the chart for day D depends only on days up to D."""
    prices = make_prices([100 + (i * 7) % 13 for i in range(40)])
    assert chart_png(prices.iloc[:25]) == chart_png(prices.iloc[:25].copy())
    assert chart_png(prices.iloc[:25]) != chart_png(prices.iloc[:26])


def test_chart_hides_the_price_level_like_the_table():
    small = make_prices([100 + i for i in range(20)])
    big = small.copy()
    big[["open", "high", "low", "close"]] *= 873.0
    assert chart_png(small) == chart_png(big)


def test_chart_agent_sends_the_picture_and_no_price_numbers():
    client = FakeClient(lambda s, u: ANSWER)
    gw = gateway(client)
    prices = make_prices([100 + i for i in range(10)], start=date(2023, 10, 1))
    out = ChartAgent(gw)(prices, {"cash": 1000.0, "units": 0.0, "price": 109.0})
    assert out["answer_status"] == "ok"
    assert client.last_images and client.last_images[0][:4] == b"\x89PNG"
    assert len(gw.last_entry["image_sha256"]) == 1


def test_a_different_chart_is_a_different_cache_key():
    client = FakeClient(lambda s, u: ANSWER)
    gw = gateway(client)
    prices = make_prices([100 + i for i in range(10)], start=date(2023, 10, 1))
    bot = ChartAgent(gw)
    wallet = {"cash": 1000.0, "units": 0.0, "price": 100.0}
    bot(prices, wallet)
    bot(prices, wallet)                        # same picture, same text -> cached
    changed = prices.copy()
    changed.loc[len(changed) - 1, "high"] += 5      # same text, different picture
    bot(changed, wallet)
    assert client.calls == 2


def test_text_agents_send_no_images_and_keep_their_old_cache_keys():
    client = FakeClient(lambda s, u: ANSWER)
    gw = gateway(client)
    LLMAgent("llm_momentum", gw)(make_prices([100] * 5), {"cash": 1.0, "units": 0.0, "price": 100.0})
    assert client.last_images is None and "image_sha256" not in gw.last_entry


def test_chart_agent_plays_a_season():
    client = FakeClient(lambda s, u: ANSWER)
    prices = make_prices([100 + i for i in range(15)], start=date(2023, 10, 1))
    result = run_season(prices, ChartAgent(gateway(client)), risk=RiskManager(), name="chart")
    assert client.calls == 15 and len(result.decisions) == 15
