"""Fact-check every reason the LLM agents gave in a saved season.

Run it with:
    python -m evals.fact_check                          # the main run (evals/results/)
    python -m evals.fact_check evals/results/runs/run_1 # any other saved run folder

It reads season_2025_decisions.csv (every decision with its reason) and the verified
price data, checks each LLM reason with arena/fact_check.py, and saves
fact_check_2025.csv (one row per decision) in the same folder. It calls no model and
costs nothing. Only the LLM agents are checked: the rule agents quote real dollar
prices, not the rescaled table the LLM saw, and their reasons are written by code.
"""

import argparse
from pathlib import Path

import pandas as pd

from arena.fact_check import check_reason
from arena.prices import load_verified_prices


def fact_check_decisions(decisions: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """One row per LLM decision: the reason, and what the fact-checker found."""
    prices = prices.reset_index(drop=True)
    day_index = {pd.Timestamp(d): i for i, d in enumerate(prices["date"])}
    rows = []
    llm_rows = decisions[decisions["strategy"].astype(str).str.startswith("llm_")]
    for row in llm_rows.itertuples(index=False):
        i = day_index[pd.Timestamp(row.date)]
        history = prices.iloc[: i + 1]  # up to and including the decision day: never the future
        rows.append({"strategy": row.strategy, "date": row.date, "reason": row.reason,
                     **check_reason(row.reason, history)})
    return pd.DataFrame(rows)


def summary(checked: pd.DataFrame) -> pd.DataFrame:
    """Per agent: how many reasons, how many could be checked, and how many were wrong."""
    if checked.empty:
        return pd.DataFrame()
    g = checked.groupby("strategy")
    out = pd.DataFrame({
        "reasons": g.size(),
        "checked": g["verdict"].apply(lambda v: int((v != "nothing to check").sum())),
        "wrong": g["verdict"].apply(lambda v: int((v == "wrong").sum())),
        "wrong_number": g["wrong_numbers"].apply(lambda v: int((v.fillna("") != "").sum())),
        "wrong_direction": g["direction_wrong"].apply(lambda v: int((v == True).sum())),  # noqa: E712
    })
    out["wrong_%_of_checked"] = (100 * out["wrong"] / out["checked"].where(out["checked"] > 0)).round(1)
    return out.reset_index()


def main():
    parser = argparse.ArgumentParser(description="Fact-check the LLM agents' reasons (free).")
    parser.add_argument("folder", nargs="?", default="evals/results",
                        help="folder with season_2025_decisions.csv (default: the main run)")
    args = parser.parse_args()
    folder = Path(args.folder)
    decisions = pd.read_csv(folder / "season_2025_decisions.csv")
    checked = fact_check_decisions(decisions, load_verified_prices())
    if checked.empty:
        print(f"No LLM decisions in {folder}/season_2025_decisions.csv; nothing to fact-check.")
        return
    checked.to_csv(folder / "fact_check_2025.csv", index=False)
    print(summary(checked).to_string(index=False))
    print("\n'checked' = reasons with at least one number or direction claim we could test.")
    print("Examples of wrong reasons:")
    for row in checked[checked["verdict"] == "wrong"].head(5).itertuples(index=False):
        why = f"numbers not in the table: {row.wrong_numbers}" if row.wrong_numbers else ""
        if row.direction_wrong:
            why += (" | " if why else "") + (f"said {row.claimed_direction}, but close moved "
                                             f"{row.close_change_1d:+.2f} (1d), {row.close_change_7d:+.2f} (7d), "
                                             f"{row.close_change_30d:+.2f} (30d)")
        print(f"  {row.strategy} {row.date}: {row.reason!r} -> {why}")
    print(f"\nSaved {folder}/fact_check_2025.csv")


if __name__ == "__main__":
    main()
