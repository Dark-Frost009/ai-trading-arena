"""Approval mode in the terminal: play a short season and say yes or no to every paper trade.

    python -m evals.approval_session                                  # rule_momentum, Q4 2023, all 92 days
    python -m evals.approval_session --agent rule_cautious --days 30
    python -m evals.approval_session --agent llm_cautious --days 10   # asks Ollama each day (~20 s/day, free)
    python -m evals.approval_session --season 2025

At the end you see three results on the same days: the agent with you approving, the agent
alone (every trade it was allowed), and buy-and-hold. Your yes/no log is saved to
evals/results/approval/ (not committed: it's your personal session).
Fake money only. This is an experiment, not financial advice.
"""

import argparse
from datetime import datetime
from pathlib import Path

from arena import llm
from arena.agents.llm_agent import LLMAgent
from arena.agents.rule_cautious import rule_cautious
from arena.agents.rule_momentum import rule_momentum
from arena.approval import TerminalApprover, always_yes
from arena.metrics import summarize
from arena.prices import load_rising_prices, load_verified_prices
from arena.risk import NoLimits, RiskManager
from arena.season import buy_and_hold, run_season
from evals.first_season import DEFAULT_LOCAL_MODEL

OUT = Path("evals/results/approval")
AGENTS = ("rule_momentum", "rule_cautious", "llm_momentum", "llm_cautious")


def make_agent(name: str):
    if name == "rule_momentum":
        return rule_momentum
    if name == "rule_cautious":
        return rule_cautious
    client = llm.OllamaClient(DEFAULT_LOCAL_MODEL)  # free, local; temperature 0, seed 42
    gateway = llm.LLMGateway(client, cache_path=Path("evals/llm_cache/approval.jsonl"),
                             log_path=OUT / "llm_calls.jsonl")
    return LLMAgent(name, gateway)


def compare(prices, name: str, approver):
    """The same agent on the same days: with the approver, alone, and buy-and-hold."""
    with_you = run_season(prices, make_agent(name), risk=RiskManager(), name=name,
                          approver=approver)
    alone = run_season(prices, make_agent(name), risk=RiskManager(), name=f"{name} alone",
                       approver=always_yes)
    baseline = run_season(prices, buy_and_hold, risk=NoLimits(), name="buy-and-hold")
    return with_you, alone, baseline


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", choices=AGENTS, default="rule_momentum")
    parser.add_argument("--season", choices=["q4-2023", "2025"], default="q4-2023")
    parser.add_argument("--days", type=int, help="only the first N days (default: the whole season)")
    args = parser.parse_args(argv)

    prices = load_rising_prices() if args.season == "q4-2023" else load_verified_prices()
    if args.days:
        prices = prices.iloc[:args.days]
    print("Fake money only. This is an experiment, not financial advice.")
    print(f"{args.agent} on {len(prices)} days. You approve or reject every trade it is allowed.")

    OUT.mkdir(parents=True, exist_ok=True)
    with_you, alone, baseline = compare(prices, args.agent, TerminalApprover())

    log = with_you.decisions
    said = log["human"].value_counts()
    print(f"\nYou approved {said.get('approved', 0)} and rejected {said.get('rejected', 0)} trades "
          f"({said.get('forced by loss limit', 0)} forced sells by the loss limit were not yours to veto).")
    labels = (f"{args.agent} + you", f"{args.agent} alone", "buy-and-hold")
    for label, result in zip(labels, (with_you, alone, baseline)):
        s = summarize(result)
        print(f"  {label:<22} return {s['total_return_%']:>7.2f}%   "
              f"max drawdown {s['max_drawdown_%']:>6.2f}%   trades {s['num_trades']}")
    path = OUT / f"session_{args.agent}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    log.to_csv(path, index=False)
    print(f"Your yes/no log: {path}")


if __name__ == "__main__":
    main()
