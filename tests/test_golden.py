"""Golden tests: pin the real 2025 results and the settings that produce them.

A "golden" test saves a known-good answer and fails if it ever changes.
If one of these fails, either something broke, or you changed a rule on purpose.
In the second case, update the numbers here AND in the README, and say why in the commit.
"""

import json

import pytest

from arena import llm
from arena.agents import rule_cautious as cautious_module
from arena.agents import rule_momentum as momentum_module
from arena.prices import load_verified_prices, read_snapshot
from arena.risk import NoLimits, RiskManager
from evals.first_season import LINEUP, LLM_CACHE, llm_lineup, play_season

GOLDEN_SCORES = {
    "buy-and-hold": {"final_value": 9247.42, "total_return_%": -7.53, "max_drawdown_%": 32.02,
                     "sharpe": 0.02, "num_trades": 2, "fees_paid": 19.26},
    "all-cash": {"final_value": 10000.0, "total_return_%": 0.0, "max_drawdown_%": 0.0,
                 "sharpe": 0.0, "num_trades": 0, "fees_paid": 0.0},
    "rule_momentum": {"final_value": 8747.09, "total_return_%": -12.53, "max_drawdown_%": 18.74,
                 "sharpe": -0.64, "num_trades": 42, "fees_paid": 298.29},
    "rule_cautious": {"final_value": 9228.90, "total_return_%": -7.71, "max_drawdown_%": 18.27,
                 "sharpe": -0.37, "num_trades": 6, "fees_paid": 28.38},
}


@pytest.fixture(scope="module")
def season():
    return play_season(read_snapshot())  # the frozen, checksum-checked 2025 data


def test_real_2025_scores_have_not_changed(season):
    scores, _, _, _, _ = season
    for name, expected in GOLDEN_SCORES.items():
        row = scores[scores["strategy"] == name].iloc[0]
        for key, value in expected.items():
            assert row[key] == pytest.approx(value, abs=0.005), f"{name} {key} changed"


def test_real_2025_random_trader_has_not_changed(season):
    scores, _, _, _, per_seed = season
    assert len(per_seed) == 20
    row = scores[scores["strategy"] == "random (mean of 20)"].iloc[0]
    assert row["total_return_%"] == pytest.approx(-6.75, abs=0.005)
    assert per_seed["total_return_%"].min() == pytest.approx(-20.65, abs=0.005)
    assert per_seed["total_return_%"].max() == pytest.approx(17.79, abs=0.005)


def test_real_2025_risk_log_has_not_changed(season):
    _, _, risk_log, _, _ = season
    assert len(risk_log) == 21
    assert set(risk_log["strategy"]) == {"rule_momentum"}
    assert risk_log["reason"].str.startswith("position limit").all()


GOLDEN_LLM_SCORES = {
    "llm_momentum": {"final_value": 8714.18, "total_return_%": -12.86, "num_trades": 319,
                     "fees_paid": 624.07},
    "llm_cautious": {"final_value": 9847.18, "total_return_%": -1.53, "num_trades": 19,
                     "fees_paid": 5.85},
}


def test_llm_season_replays_from_cache_for_free(tmp_path):
    """The two LLM agents replay 2025 from the saved answers only, with the same numbers.

    NoSpendClient stops the season if any answer is missing from the cache, so this
    test can never call a model or spend money.
    """
    model_ids = {json.loads(line)["model"]
                 for line in LLM_CACHE.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert model_ids == {"ollama:qwen3:4b-instruct"}
    gateway = llm.LLMGateway(llm.NoSpendClient(model_ids.pop()), cache_path=LLM_CACHE,
                             log_path=tmp_path / "llm_calls.jsonl")

    # Same loader as the real run: the day is part of each cache key, and this loader
    # gives the dates in the same form the run used.
    scores, _, _, decisions, _ = play_season(load_verified_prices(), extra_lineup=llm_lineup(gateway))

    # The 2025 season used prompt v1 (no retry). Its 70 cut-off llm_cautious answers are
    # now marked "error" instead of passing silently as holds; the numbers do not change.
    errors = decisions[decisions["answer_status"] == "error"].groupby("strategy").size().to_dict()
    assert errors == {"llm_cautious": 70}

    assert gateway.paid_calls == 0
    assert gateway.cache_hits == 730
    for name, expected in GOLDEN_LLM_SCORES.items():
        row = scores[scores["strategy"] == name].iloc[0]
        for key, value in expected.items():
            assert row[key] == pytest.approx(value, abs=0.005), f"{name} {key} changed"


def test_lineup_risk_flags():
    """Agents play under the risk manager; only buy-and-hold has no limits."""
    referees = {name: referee for name, _, referee in LINEUP}
    assert referees == {"buy-and-hold": NoLimits, "all-cash": NoLimits, "rule_momentum": RiskManager,
                        "rule_cautious": RiskManager}


def test_default_limits():
    risk = RiskManager()
    assert (risk.max_position, risk.max_drawdown, risk.cooldown_days) == (0.75, 0.20, 7)


def test_agent_settings():
    assert momentum_module.LOOKBACK_DAYS == 20
    assert (cautious_module.WINDOW_DAYS, cautious_module.CALM, cautious_module.WILD,
            cautious_module.BUY_SIZE) == (14, 0.02, 0.03, 0.5)
