"""Tests for skill vs luck: each agent ranked against the 20 random runs."""

import pandas as pd

from evals import skill_vs_luck
from evals.skill_vs_luck import luck_rank, table, to_markdown

RANDOM = [float(x) for x in range(-10, 10)]   # 20 made-up random results: -10 ... +9


def test_counts_random_runs_beaten():
    assert luck_rank(0.5, RANDOM)["beaten"] == 11   # beats -10 ... 0


def test_a_tie_is_not_a_win():
    assert luck_rank(9.0, RANDOM)["beaten"] == 19   # ties with +9, beats the other 19


def test_verdicts():
    assert luck_rank(9.5, RANDOM)["verdict"] == "better than luck usually gives"    # 20 of 20
    assert luck_rank(8.5, RANDOM)["verdict"] == "better than luck usually gives"    # 19 of 20
    assert luck_rank(7.5, RANDOM)["verdict"] == "inside the range luck gives"       # 18 of 20
    assert luck_rank(-11.0, RANDOM)["verdict"] == "worse than every random run"


def test_baselines_are_not_ranked_and_runs_are_labelled():
    scores = pd.DataFrame([
        {"strategy": "buy-and-hold", "total_return_%": -12.9},
        {"strategy": "random (mean of 20)", "total_return_%": -8.5},
        {"strategy": "llm_momentum (temp 0)", "total_return_%": -7.3},
        {"strategy": "llm_momentum", "run": 2, "total_return_%": 9.5},
    ])
    t = table(scores, RANDOM, "Q1 2025")
    assert t["agent"].tolist() == ["llm_momentum (temp 0)", "llm_momentum run 2"]
    assert t["beaten"].tolist() == [3, 20]
    text = to_markdown(t, {"Q1 2025": RANDOM})
    assert "| llm_momentum run 2 | +9.50% | 20 of 20 | better than luck usually gives | - |" in text


def test_real_2025_season_no_agent_is_above_luck():
    full = pd.read_csv("evals/results/season_2025_scores.csv")
    rr = pd.read_csv("evals/results/season_2025_random.csv")["total_return_%"]
    t = table(full, rr, "Full 2025 season").set_index("agent")
    assert t.loc["llm_cautious", "beaten"] == 15
    assert (t["verdict"] == "inside the range luck gives").all()


def test_q1_section_appears_when_q1_results_exist(tmp_path, monkeypatch):
    q1 = tmp_path / "q1"
    (q1 / "run_1").mkdir(parents=True)
    pd.DataFrame([{"strategy": "buy-and-hold", "total_return_%": -12.9},
                  {"strategy": "llm_cautious (temp 0)", "total_return_%": -1.63}]).to_csv(q1 / "baselines.csv", index=False)
    pd.DataFrame({"total_return_%": RANDOM}).to_csv(q1 / "random_seeds.csv", index=False)
    pd.DataFrame([{"run": 1, "strategy": "llm_cautious", "total_return_%": -2.0}]).to_csv(q1 / "run_1" / "scores.csv", index=False)
    for f in ("season_2025_scores.csv", "season_2025_random.csv"):
        (tmp_path / f).write_bytes(open(f"evals/results/{f}", "rb").read())
    monkeypatch.setattr(skill_vs_luck, "RESULTS", tmp_path)
    monkeypatch.setattr(skill_vs_luck, "Q1", q1)
    monkeypatch.setattr(skill_vs_luck, "RISING", tmp_path / "rising")
    skill_vs_luck.main()
    text = (tmp_path / "skill_vs_luck.md").read_text(encoding="utf-8")
    assert "## Q1 2025" in text and "| llm_cautious run 1 | -2.00% | 8 of 20 |" in text


def test_agents_are_compared_with_holding_cash():
    scores = pd.DataFrame([
        {"strategy": "buy-and-hold", "total_return_%": -12.9},
        {"strategy": "all-cash", "total_return_%": 0.0},
        {"strategy": "llm_cautious", "total_return_%": -0.51},
        {"strategy": "llm_momentum", "total_return_%": 3.0},
    ])
    t = table(scores, RANDOM, "Q1 2025").set_index("agent")
    assert "all-cash" not in t.index                      # a baseline, not ranked
    assert t.loc["llm_cautious", "beats_cash"] == False   # noqa: E712
    assert t.loc["llm_momentum", "beats_cash"] == True    # noqa: E712
    text = to_markdown(t.reset_index(), {"Q1 2025": RANDOM})
    assert "| llm_cautious | -0.51% | 10 of 20 | inside the range luck gives | no |" in text
