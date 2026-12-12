"""Show the exact prompt an LLM agent would get on one day. Makes NO API call and costs nothing.

    python -m evals.llm_preview                      # llm_momentum on 2025-06-15
    python -m evals.llm_preview llm_cautious 2025-10-10

The wallet in the example is fixed at half cash, half in the asset (in a real run it is
whatever the agent holds that day). Everything else is built by the same code the real
run uses (arena/agents/llm_agent.py), and a test checks the two match.
"""

import sys
from datetime import date

import pandas as pd

from arena.agents.llm_agent import STYLES, RULES, render_view
from arena.prices import read_snapshot

DEFAULT_AGENT = "llm_momentum"
DEFAULT_DAY = "2025-06-15"


def prompt_for_day(prices: pd.DataFrame, agent: str, day: str, wallet: dict | None = None):
    """Return (system, user) exactly as the agent would send them on `day`."""
    target = date.fromisoformat(day)
    dates = pd.to_datetime(prices["date"]).dt.date
    history = prices[dates <= target].reset_index(drop=True)
    if history.empty or dates.iloc[len(history) - 1] != target:
        raise ValueError(f"{day} is not a day in the season")
    if wallet is None:
        close = float(history["close"].iloc[-1])
        wallet = {"cash": 5_000.0, "units": 5_000.0 / close, "price": close}  # half in, half out
    return STYLES[agent] + "\n\n" + RULES, render_view(history, wallet)


def main():
    agent = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AGENT
    day = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DAY
    system, user = prompt_for_day(read_snapshot(), agent, day)
    print(f"===== {agent} on {day} (example wallet: half cash, half in the asset) =====")
    print("----- system prompt -----")
    print(system)
    print("----- user message -----")
    print(user)
    print(f"----- about {len(system) + len(user):,} characters, "
          f"roughly {(len(system) + len(user)) // 3:,} tokens (estimate) -----")


if __name__ == "__main__":
    main()
