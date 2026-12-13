"""Tests for the multi-run report, on small made-up result tables."""

import pandas as pd
import pytest

from evals.multi_run_report import build_report, spread

BASE = pd.DataFrame([{"strategy": n, "total_return_%": r, "max_drawdown_%": 10.0, "num_trades": 2.0}
                     for n, r in [("buy-and-hold", -12.9), ("llm_momentum (temp 0)", -7.3),
                                  ("llm_cautious (temp 0)", -1.63)]])


def runs(rows):
    return pd.DataFrame([{"run": n, "strategy": a, "total_return_%": r} for n, a, r in rows])


THREE = runs([(1, "llm_momentum", -10.0), (2, "llm_momentum", -14.0), (3, "llm_momentum", -6.0),
              (1, "llm_cautious", -2.0), (2, "llm_cautious", -1.0), (3, "llm_cautious", -3.0)])


def test_spread_over_three_runs():
    s = spread(THREE, "llm_momentum", -12.9)
    assert (s["worst_%"], s["best_%"], s["mean_%"], s["std_pts"]) == (-14.0, -6.0, -10.0, 4.0)
    assert s["beat_buy_and_hold"] == 2


def test_report_shows_temp0_separately_and_counts_wins():
    text = build_report(BASE, THREE, [])
    assert "| llm_momentum | -7.30% | 3 | -14.00% | -6.00% | -10.00% | 4.00 pts | 2 of 3 |" in text
    assert "llm_cautious beat buy-and-hold (-12.90%) in 3 of 3 runs." in text
    assert "holding cash" not in text   # no all-cash row in these made-up baselines
    assert "Not financial advice" in text


def test_one_run_has_no_spread():
    text = build_report(BASE, runs([(1, "llm_momentum", -10.0)]), [])
    assert "| 1 | -10.00% | -10.00% | -10.00% | - |" in text
    assert "no spread can be measured" in text


def test_no_runs_yet():
    assert "No repeat runs finished yet." in build_report(BASE, pd.DataFrame(columns=["run", "strategy"]), [])


def test_cost_time_and_cut_off_table():
    summary = [{"run": 1, "model": "ollama:qwen3:4b-instruct@temperature=0.7,seed=1", "answers": 180,
                "seconds_of_model_time": 10800.0, "cost_usd": 0.0,
                "cut_off_by_agent": {"llm_momentum": {"cut_off": 0}, "llm_cautious": {"cut_off": 12}}}]
    text = build_report(BASE, THREE, summary)
    assert "| 1 | ollama:qwen3:4b-instruct@temperature=0.7,seed=1 | 180 | 180 min | 60.0 | $0.00 | 0 / 12 |" in text


def test_missing_buy_and_hold_is_an_error():
    with pytest.raises(ValueError, match="buy-and-hold"):
        build_report(BASE[BASE["strategy"] != "buy-and-hold"], THREE, [])


def test_runs_are_compared_with_holding_cash():
    base = pd.concat([BASE, pd.DataFrame([{"strategy": "all-cash", "total_return_%": 0.0,
                                           "max_drawdown_%": 0.0, "num_trades": 0.0}])])
    text = build_report(base, THREE, [])
    assert "llm_cautious beat buy-and-hold (-12.90%) in 3 of 3 runs, and beat simply holding cash (+0.00%) in 0 of 3." in text
