"""Tests for the leaderboard. They use small made-up score tables, so they don't
depend on whichever season was played last."""

import pandas as pd
import pytest

from evals.leaderboard import build_leaderboard, kind_of, random_range, to_markdown


def scores(rows):
    """Make a scores table like season_2025_scores.csv from (strategy, return) pairs."""
    return pd.DataFrame([
        {"strategy": name, "start_value": 10000.0, "final_value": 10000 * (1 + r / 100),
         "total_return_%": r, "max_drawdown_%": 10.0, "sharpe": 0.1,
         "num_trades": 4.0, "fees_paid": 5.0}
        for name, r in rows
    ])


REAL_2025 = [("buy-and-hold", -7.53), ("rule_momentum", -12.53),
             ("rule_cautious", -7.71), ("random (mean of 20)", -6.75)]


def test_ranks_best_return_first():
    board = build_leaderboard(scores(REAL_2025))
    assert board["strategy"].tolist() == ["random (mean of 20)", "buy-and-hold",
                                          "rule_cautious", "rule_momentum"]
    assert board["rank"].tolist() == [1, 2, 3, 4]


def test_gap_to_buy_and_hold_in_points():
    board = build_leaderboard(scores(REAL_2025)).set_index("strategy")
    assert board.loc["rule_momentum", "vs_buy_and_hold_pts"] == pytest.approx(-5.00)
    assert board.loc["rule_cautious", "vs_buy_and_hold_pts"] == pytest.approx(-0.18)
    assert board.loc["buy-and-hold", "vs_buy_and_hold_pts"] == 0


def test_a_tie_is_not_a_win_and_baseline_never_beats_itself():
    board = build_leaderboard(scores([("buy-and-hold", 5.0), ("llm_momentum", 5.0),
                                      ("llm_cautious", 5.01)])).set_index("strategy")
    assert not board.loc["llm_momentum", "beats_buy_and_hold"]
    assert board.loc["llm_cautious", "beats_buy_and_hold"]
    assert not board.loc["buy-and-hold", "beats_buy_and_hold"]


def test_losing_agents_are_reported_as_losing():
    text = to_markdown(build_leaderboard(scores(REAL_2025)))
    assert "Agents that beat buy-and-hold on return: none." in text
    assert "Not financial advice" in text


def test_winning_agent_is_named():
    text = to_markdown(build_leaderboard(scores([("buy-and-hold", -7.53), ("llm_cautious", -2.0)])))
    assert "Agents that beat buy-and-hold on return: llm_cautious." in text


def test_random_baseline_beating_buy_and_hold_is_not_counted_as_an_agent_win():
    text = to_markdown(build_leaderboard(scores(REAL_2025)))
    assert "none." in text  # random is rank 1 but it is a baseline, not an agent


def test_missing_baseline_is_an_error():
    with pytest.raises(ValueError, match="buy-and-hold"):
        build_leaderboard(scores([("rule_momentum", 1.0)]))


def test_duplicate_strategy_is_an_error():
    with pytest.raises(ValueError, match="twice"):
        build_leaderboard(scores([("buy-and-hold", 1.0), ("rule_momentum", 2.0), ("rule_momentum", 3.0)]))


def test_kinds():
    assert kind_of("buy-and-hold") == "baseline"
    assert kind_of("random (mean of 20)") == "baseline"
    assert kind_of("rule_cautious") == "rule agent"
    assert kind_of("llm_momentum") == "LLM agent"


def test_random_range_text():
    per_seed = pd.DataFrame({"total_return_%": [-20.65, 3.0, 17.79]})
    assert random_range(per_seed) == "-20.65% to +17.79% over 3 seeds"


def test_does_not_change_the_input_table():
    table = scores(REAL_2025)
    before = table.copy()
    build_leaderboard(table)
    pd.testing.assert_frame_equal(table, before)


def test_markdown_has_one_line_per_strategy():
    board = build_leaderboard(scores(REAL_2025))
    rows = [line for line in to_markdown(board).splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert len(rows) == 4
    assert rows[0].startswith("| 1 | random (mean of 20) | baseline | -6.75% | +0.78 pts |")


def test_all_cash_is_a_baseline_and_agents_are_compared_with_it():
    assert kind_of("all-cash") == "baseline"
    text = to_markdown(build_leaderboard(scores(REAL_2025 + [("all-cash", 0.0), ("llm_cautious", -1.53)])))
    assert "Agents that beat simply holding cash (+0.00%): none." in text
