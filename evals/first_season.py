"""The first season: every strategy plays 2025 with the same $10,000 of fake money.

Run it with:
    python -m evals.first_season

It prints a scorecard and saves three files in evals/results/:
- season_2025_scores.csv   one row per strategy (return, drawdown, Sharpe, trades, fees)
- season_2025_equity.csv   each strategy's portfolio value on every day
- season_2025_risk_log.csv every time the risk manager changed an agent's decision, and why
- season_2025_decisions.csv every decision on every day: action, size, confidence, reason

The agents (Momentum, Cautious) play with the risk manager on. Buy-and-hold plays
without it, so it stays a plain reference point. Everything here is plain code:
no AI model is called, so running it costs nothing and gives the same numbers every time.
"""

from pathlib import Path

import pandas as pd

from arena.agents.cautious import cautious
from arena.agents.momentum import momentum
from arena.metrics import summarize
from arena.prices import load_verified_prices
from arena.risk import RiskManager
from arena.season import buy_and_hold, run_season

RESULTS_DIR = Path("evals/results")

# (name, strategy, use the risk manager?)
LINEUP = [
    ("buy-and-hold", buy_and_hold, False),
    ("momentum", momentum, True),
    ("cautious", cautious, True),
]


def play_season(prices: pd.DataFrame):
    """Run every strategy in LINEUP. Returns (scores, equity, risk_log, decisions) as tables."""
    scores, equity, risk_rows, decisions = [], [], [], []
    for name, strategy, use_risk in LINEUP:
        risk = RiskManager() if use_risk else None
        result = run_season(prices, strategy, name=name, risk=risk)
        scores.append(summarize(result))
        equity.append(result.equity.assign(strategy=name))
        decisions.append(result.decisions.assign(strategy=name))
        for note in (risk.log if risk else []):
            risk_rows.append({"strategy": name, "date": note.date, "asked": str(note.asked),
                              "approved": str(note.approved), "reason": note.reason})
    risk_log = pd.DataFrame(risk_rows, columns=["strategy", "date", "asked", "approved", "reason"])
    return (pd.DataFrame(scores), pd.concat(equity, ignore_index=True), risk_log,
            pd.concat(decisions, ignore_index=True))


def main():
    prices = load_verified_prices()  # stops if prices.duckdb was edited
    scores, equity, risk_log, decisions = play_season(prices)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS_DIR / "season_2025_scores.csv", index=False)
    equity.to_csv(RESULTS_DIR / "season_2025_equity.csv", index=False)
    risk_log.to_csv(RESULTS_DIR / "season_2025_risk_log.csv", index=False)
    decisions.to_csv(RESULTS_DIR / "season_2025_decisions.csv", index=False)

    first, last = (pd.Timestamp(prices["date"].iloc[i]).date() for i in (0, -1))
    print(f"Season {first} to {last} ({len(prices)} days), $10,000 fake money each.\n")
    print(scores.to_string(index=False))
    baseline = scores.loc[scores["strategy"] == "buy-and-hold", "total_return_%"].iloc[0]
    print()
    for _, row in scores[scores["strategy"] != "buy-and-hold"].iterrows():
        verdict = "beat" if row["total_return_%"] > baseline else "did NOT beat"
        print(f"{row['strategy']} {verdict} buy-and-hold on return "
              f"({row['total_return_%']}% vs {baseline}%).")
    print(f"\nRisk manager changed {len(risk_log)} decisions "
          f"({risk_log['reason'].str.split(':').str[0].value_counts().to_dict()}). "
          f"Files saved in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
