"""Show the exact prompt an LLM agent would get on one day. Costs nothing.

    python -m evals.llm_preview                      # llm_momentum on 2025-06-15
    python -m evals.llm_preview llm_cautious 2025-10-10
    python -m evals.llm_preview llm_momentum 2025-06-15 --run   # also ask the free local
                                                                # model and time the answer

Without --run nothing is sent anywhere. With --run the prompt goes only to Ollama on this
computer (free); the answer is shown but not saved to the season cache.

The wallet in the example is fixed at half cash, half in the asset (in a real run it is
whatever the agent holds that day). Everything else is built by the same code the real
run uses (arena/agents/llm_agent.py), and a test checks the two match.
"""

import sys
import time
from datetime import date

import pandas as pd

from arena.agents.llm_agent import CURRENT_PROMPT, PROMPT_VERSIONS, STYLES, render_view
from arena.prices import read_snapshot

DEFAULT_AGENT = "llm_momentum"
DEFAULT_DAY = "2025-06-15"


def prompt_for_day(prices: pd.DataFrame, agent: str, day: str, wallet: dict | None = None,
                   version: str = CURRENT_PROMPT):
    """Return (system, user) exactly as the agent would send them on `day`
    (with prompt `version`: v2 is the current one, v1 the one before the cut-off fix)."""
    target = date.fromisoformat(day)
    dates = pd.to_datetime(prices["date"]).dt.date
    history = prices[dates <= target].reset_index(drop=True)
    if history.empty or dates.iloc[len(history) - 1] != target:
        raise ValueError(f"{day} is not a day in the season")
    if wallet is None:
        close = float(history["close"].iloc[-1])
        wallet = {"cash": 5_000.0, "units": 5_000.0 / close, "price": close}  # half in, half out
    return STYLES[agent] + "\n\n" + PROMPT_VERSIONS[version], render_view(history, wallet)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    agent = args[0] if len(args) > 0 else DEFAULT_AGENT
    day = args[1] if len(args) > 1 else DEFAULT_DAY
    system, user = prompt_for_day(read_snapshot(), agent, day)
    print(f"===== {agent} on {day} (example wallet: half cash, half in the asset) =====")
    print("----- system prompt -----")
    print(system)
    print("----- user message -----")
    print(user)
    print(f"----- about {len(system) + len(user):,} characters, "
          f"roughly {(len(system) + len(user)) // 3:,} tokens (estimate) -----")

    if "--run" in sys.argv:
        from arena.agents.llm_agent import parse_answer
        from arena.llm import OllamaClient
        from evals.first_season import DEFAULT_LOCAL_MODEL

        client = OllamaClient(DEFAULT_LOCAL_MODEL)
        started = time.perf_counter()
        reply = client.complete(system, user)
        seconds = time.perf_counter() - started
        print(f"----- answer from {client.model_id} in {seconds:.1f} s "
              f"({reply.input_tokens} input tokens, {reply.output_tokens} output tokens, $0) -----")
        print(reply.text)
        print("parsed:", parse_answer(reply.text))
        print(f"A full season is 730 calls, so roughly {730 * seconds / 60:.0f} minutes at this speed.")


if __name__ == "__main__":
    main()
