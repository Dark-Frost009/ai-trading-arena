"""The leaderboard: ranks every strategy from a season that has already been played.

Run it with:
    python -m evals.leaderboard

It does not play the season again. It only reads the files that
`python -m evals.first_season` saved in evals/results/:
- season_2025_scores.csv  one row per strategy
- season_2025_random.csv  the random trader's score for each seed (for its range)

and writes two new files next to them:
- leaderboard_2025.csv    the ranked table, for code
- leaderboard_2025.md     the same table as Markdown, to paste into the README

Strategies are ranked by total return, best first. Every row is also compared with
buy-and-hold, the baseline every agent has to beat: "vs buy-and-hold" is the
difference in percentage points (-12.53% against -7.53% is -5.00 points).
A strategy only "beats" buy-and-hold if its return is strictly higher; a tie is not a win.
"""

from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("evals/results")
SCORES_FILE = RESULTS_DIR / "season_2025_scores.csv"
RANDOM_FILE = RESULTS_DIR / "season_2025_random.csv"
BASELINE = "buy-and-hold"
CASH = "all-cash"

COLUMNS = ["rank", "strategy", "kind", "total_return_%", "vs_buy_and_hold_pts",
           "beats_buy_and_hold", "max_drawdown_%", "sharpe", "num_trades", "fees_paid"]

NOTE = ("One season (2025), one coin (BTC), fake money. "
        "Past results say nothing about future prices. Not financial advice.")


def kind_of(strategy: str) -> str:
    """Label each row so a reader can tell baselines from agents."""
    if strategy in (BASELINE, CASH) or strategy.startswith("random"):
        return "baseline"
    if strategy.startswith("llm_"):
        return "LLM agent"
    if strategy.startswith("rule_"):
        return "rule agent"
    return "other"


def build_leaderboard(scores: pd.DataFrame) -> pd.DataFrame:
    """Rank the strategies by total return and compare each one with buy-and-hold."""
    if BASELINE not in set(scores["strategy"]):
        raise ValueError(f"The scores have no {BASELINE!r} row, so there is nothing to compare against")
    if scores["strategy"].duplicated().any():
        raise ValueError("A strategy appears twice in the scores")

    baseline = float(scores.loc[scores["strategy"] == BASELINE, "total_return_%"].iloc[0])
    board = scores.copy()
    board["kind"] = board["strategy"].map(kind_of)
    board["vs_buy_and_hold_pts"] = (board["total_return_%"] - baseline).round(2)
    board["beats_buy_and_hold"] = board["total_return_%"] > baseline
    board.loc[board["strategy"] == BASELINE, "beats_buy_and_hold"] = False  # it can't beat itself
    board["num_trades"] = board["num_trades"].astype(float)

    # Best return first. "stable" keeps the original order for exact ties, so reruns match.
    board = board.sort_values("total_return_%", ascending=False, kind="stable").reset_index(drop=True)
    board["rank"] = range(1, len(board) + 1)
    return board[COLUMNS]


def random_range(per_seed: pd.DataFrame) -> str:
    """The random trader's worst and best seed, e.g. '-20.65% to +17.79% over 20 seeds'."""
    r = per_seed["total_return_%"]
    return f"{r.min():+.2f}% to {r.max():+.2f}% over {len(r)} seeds"


def to_markdown(board: pd.DataFrame, random_note: str | None = None) -> str:
    """A plain Markdown table, written by hand so no extra package is needed."""
    lines = [
        "| Rank | Strategy | Kind | Return | vs buy-and-hold | Beats it? | Max drawdown | Sharpe | Trades | Fees |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in board.to_dict("records"):
        beats = "-" if row["strategy"] == BASELINE else ("yes" if row["beats_buy_and_hold"] else "no")
        lines.append(
            f"| {row['rank']} | {row['strategy']} | {row['kind']} | {row['total_return_%']:+.2f}% "
            f"| {row['vs_buy_and_hold_pts']:+.2f} pts | {beats} | {row['max_drawdown_%']:.2f}% "
            f"| {row['sharpe']:.2f} | {row['num_trades']:g} | ${row['fees_paid']:,.2f} |"
        )
    agents = board[board["kind"].str.endswith("agent")]
    winners = agents[agents["beats_buy_and_hold"]]["strategy"].tolist()
    lines.append("")
    lines.append(f"Agents that beat buy-and-hold on return: {', '.join(winners) if winners else 'none'}.")
    if CASH in set(board["strategy"]):
        cash = float(board.loc[board["strategy"] == CASH, "total_return_%"].iloc[0])
        above_cash = agents[agents["total_return_%"] > cash]["strategy"].tolist()
        lines.append(f"Agents that beat simply holding cash ({cash:+.2f}%): "
                     f"{', '.join(above_cash) if above_cash else 'none'}.")
    if random_note:
        lines.append(f"Random trader range: {random_note}. Its row above is the average.")
    lines.append(NOTE)
    return "\n".join(lines) + "\n"


def main():
    scores = pd.read_csv(SCORES_FILE)
    board = build_leaderboard(scores)
    random_note = random_range(pd.read_csv(RANDOM_FILE)) if RANDOM_FILE.exists() else None
    text = to_markdown(board, random_note)
    board.to_csv(RESULTS_DIR / "leaderboard_2025.csv", index=False)
    (RESULTS_DIR / "leaderboard_2025.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {RESULTS_DIR}/leaderboard_2025.csv and leaderboard_2025.md")


if __name__ == "__main__":
    main()
