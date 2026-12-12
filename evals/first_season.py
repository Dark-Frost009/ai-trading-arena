"""The first season: every strategy plays 2025 with the same $10,000 of fake money.

Run it with:
    python -m evals.first_season

It prints a scorecard and saves three files in evals/results/:
- season_2025_scores.csv   one row per strategy (return, drawdown, Sharpe, trades, fees)
- season_2025_equity.csv   each strategy's portfolio value on every day
- season_2025_risk_log.csv every time the risk manager changed an agent's decision, and why
- season_2025_decisions.csv every decision on every day: action, size, confidence, reason
- season_2025_random.csv    the random trader's score for each of its 20 seeds

The random trader is run once per seed (20 times). The scorecard shows its average,
and the printout shows the range from its worst to its best seed.

The agents and the random trader play under the risk manager. Buy-and-hold plays
with NoLimits, so it stays a plain reference point. Everything here is plain code:
no AI model is called, so running it costs nothing and gives the same numbers every time.
"""

from pathlib import Path

import pandas as pd

from arena.agents.rule_cautious import rule_cautious
from arena.agents.rule_momentum import rule_momentum
from arena.agents.random_trader import SEEDS, make_random_trader
from arena.metrics import summarize
from arena.prices import load_verified_prices
from arena.risk import NoLimits, RiskManager
from arena.season import buy_and_hold, run_season

RESULTS_DIR = Path("evals/results")

# (name, strategy, referee). A fresh referee is made for every run.
LINEUP = [
    ("buy-and-hold", buy_and_hold, NoLimits),
    ("rule_momentum", rule_momentum, RiskManager),
    ("rule_cautious", rule_cautious, RiskManager),
]


def play_random(prices: pd.DataFrame, seeds=SEEDS) -> pd.DataFrame:
    """Run the random trader once per seed, under the same risk manager as the agents."""
    rows = []
    for seed in seeds:
        result = run_season(prices, make_random_trader(seed), name=f"random-seed-{seed}",
                            risk=RiskManager())
        rows.append({"seed": seed, **summarize(result)})
    return pd.DataFrame(rows)


def random_summary(per_seed: pd.DataFrame) -> dict:
    """One scorecard row for the random trader: the average over all seeds."""
    numbers = ["final_value", "total_return_%", "max_drawdown_%", "sharpe", "num_trades", "fees_paid"]
    row = {"strategy": f"random (mean of {len(per_seed)})", "start_value": per_seed["start_value"].iloc[0]}
    row.update({k: round(float(per_seed[k].mean()), 2) for k in numbers})
    return row


def play_season(prices: pd.DataFrame, seeds=SEEDS):
    """Run every strategy in LINEUP plus the random trader.

    Returns (scores, equity, risk_log, decisions, random_per_seed) as tables.
    """
    scores, equity, risk_rows, decisions = [], [], [], []
    for name, strategy, referee in LINEUP:
        risk = referee()
        result = run_season(prices, strategy, name=name, risk=risk)
        scores.append(summarize(result))
        equity.append(result.equity.assign(strategy=name))
        decisions.append(result.decisions.assign(strategy=name))
        for note in risk.log:
            risk_rows.append({"strategy": name, "date": note.date, "asked": str(note.asked),
                              "approved": str(note.approved), "reason": note.reason})
    risk_log = pd.DataFrame(risk_rows, columns=["strategy", "date", "asked", "approved", "reason"])
    per_seed = play_random(prices, seeds)
    scores.append(random_summary(per_seed))
    return (pd.DataFrame(scores), pd.concat(equity, ignore_index=True), risk_log,
            pd.concat(decisions, ignore_index=True), per_seed)


def main():
    prices = load_verified_prices()  # stops if prices.duckdb was edited
    scores, equity, risk_log, decisions, per_seed = play_season(prices)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS_DIR / "season_2025_scores.csv", index=False)
    equity.to_csv(RESULTS_DIR / "season_2025_equity.csv", index=False)
    risk_log.to_csv(RESULTS_DIR / "season_2025_risk_log.csv", index=False)
    decisions.to_csv(RESULTS_DIR / "season_2025_decisions.csv", index=False)
    per_seed.to_csv(RESULTS_DIR / "season_2025_random.csv", index=False)

    first, last = (pd.Timestamp(prices["date"].iloc[i]).date() for i in (0, -1))
    print(f"Season {first} to {last} ({len(prices)} days), $10,000 fake money each.\n")
    print(scores.to_string(index=False))
    baseline = scores.loc[scores["strategy"] == "buy-and-hold", "total_return_%"].iloc[0]
    print()
    r = per_seed["total_return_%"]
    print(f"Random trader over {len(per_seed)} seeds: return from {r.min()}% to {r.max()}%, "
          f"average {round(r.mean(), 2)}%. {int((r > baseline).sum())} of {len(r)} seeds beat buy-and-hold.")
    for _, row in scores[scores["strategy"].isin([n for n, _, _ in LINEUP if n != "buy-and-hold"])].iterrows():
        verdict = "beat" if row["total_return_%"] > baseline else "did NOT beat"
        print(f"{row['strategy']} {verdict} buy-and-hold on return "
              f"({row['total_return_%']}% vs {baseline}%).")
    print(f"\nRisk manager changed {len(risk_log)} agent decisions "
          f"({risk_log['reason'].str.split(':').str[0].value_counts().to_dict()}). "
          f"Files saved in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
