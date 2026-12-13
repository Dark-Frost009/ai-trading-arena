"""Skill vs luck: rank each agent against the 20 random-trader runs.

Run it with:
    python -m evals.skill_vs_luck

The random trader rolls dice instead of thinking, and we played it with 20 different seeds.
Those 20 results show what luck alone produces on the same days. For each agent we count
how many of the 20 random runs it beat:
- 19 or 20 of 20 (top 5%): better than luck usually gives on these days.
- 1 to 18 of 20: inside the range luck gives; we can't call it skill.
- 0 of 20: worse than every random run.
20 runs is a small sample and this is one market period, so the top-5% line is a rough
guide, not a proof of skill. It reads saved files only and costs nothing.

The random trader always holds some BTC, so in a falling market a strategy that just sits
in cash beats most random runs without any skill. That is why each agent is also compared
with the all-cash baseline (never buys, always 0%): "beats cash?" says whether its trading
did better than doing nothing at all.

It writes evals/results/skill_vs_luck.md, covering:
- the full 2025 season (evals/results/season_2025_scores.csv and season_2025_random.csv)
- Q1 2025 (evals/results/q1/), including every finished repeat run, if those files exist.
"""

from pathlib import Path

import pandas as pd

RESULTS = Path("evals/results")
Q1 = RESULTS / "q1"
SKILL_LINE = 19  # beat at least 19 of 20 random runs (top 5%)


def luck_rank(agent_return: float, random_returns) -> dict:
    """How many random runs the agent beat (strictly higher return; a tie is not a win)."""
    r = pd.Series(random_returns, dtype=float)
    beaten = int((agent_return > r).sum())
    line = round(len(r) * SKILL_LINE / 20)
    if beaten >= line:
        verdict = "better than luck usually gives"
    elif beaten == 0:
        verdict = "worse than every random run"
    else:
        verdict = "inside the range luck gives"
    return {"beaten": beaten, "of": len(r), "verdict": verdict}


BASELINES = ["buy-and-hold", "all-cash"]


def table(scores: pd.DataFrame, random_returns, period: str) -> pd.DataFrame:
    agents = scores[~scores["strategy"].isin(BASELINES) & ~scores["strategy"].str.startswith("random")]
    cash_rows = scores.loc[scores["strategy"] == "all-cash", "total_return_%"]
    cash = float(cash_rows.iloc[0]) if len(cash_rows) else None
    out = []
    for _, s in agents.iterrows():
        label = s["strategy"] if "run" not in s or pd.isna(s.get("run")) else f"{s['strategy']} run {int(s['run'])}"
        out.append({"period": period, "agent": label, "return_%": s["total_return_%"],
                    **luck_rank(s["total_return_%"], random_returns),
                    "beats_cash": None if cash is None else bool(s["total_return_%"] > cash)})
    return pd.DataFrame(out)


def to_markdown(t: pd.DataFrame, random_returns_by_period: dict) -> str:
    lines = ["# Skill vs luck", "",
             "Each agent's return compared with the 20 random-trader runs on the same days. "
             "19 or 20 of 20 is the rough line for 'better than luck'. One coin, fake money, "
             "not financial advice.", ""]
    for period, rr in random_returns_by_period.items():
        r = pd.Series(rr)
        lines += [f"## {period}", "",
                  f"Random runs: worst {r.min():+.2f}%, median {r.median():+.2f}%, best {r.max():+.2f}%.", "",
                  "| Agent | Return | Random runs beaten | Verdict | Beats cash (0%)? |", "|---|---|---|---|---|"]
        for row in t[t["period"] == period].to_dict("records"):
            cash = "-" if row["beats_cash"] is None or pd.isna(row["beats_cash"]) else ("yes" if row["beats_cash"] else "no")
            lines.append(f"| {row['agent']} | {row['return_%']:+.2f}% | {row['beaten']} of {row['of']} "
                         f"| {row['verdict']} | {cash} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parts, randoms = [], {}
    full = pd.read_csv(RESULTS / "season_2025_scores.csv")
    rr = pd.read_csv(RESULTS / "season_2025_random.csv")["total_return_%"].tolist()
    parts.append(table(full, rr, "Full 2025 season")); randoms["Full 2025 season"] = rr
    if (Q1 / "baselines.csv").exists():
        q1_rr = pd.read_csv(Q1 / "random_seeds.csv")["total_return_%"].tolist()
        q1 = [pd.read_csv(Q1 / "baselines.csv")] + [pd.read_csv(f) for f in sorted(Q1.glob("run_*/scores.csv"))]
        parts.append(table(pd.concat(q1, ignore_index=True), q1_rr, "Q1 2025")); randoms["Q1 2025"] = q1_rr
    t = pd.concat(parts, ignore_index=True)
    text = to_markdown(t, randoms)
    (RESULTS / "skill_vs_luck.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {RESULTS}/skill_vs_luck.md")


if __name__ == "__main__":
    main()
