"""LLM traders: the same Momentum and Cautious ideas, but an LLM makes the call.

Each day the agent turns what it is allowed to see into plain text, sends it to the
LLM with a short "trading style" instruction, and reads back JSON:
    {"action": "buy" | "sell" | "hold", "size": 0-1, "confidence": 0-1, "reason": "..."}
It never trades by itself: the season sends every answer to the risk manager first.

What the LLM sees (and why):
- The last 30 days of open, high, low, close and volume. Nothing after today.
- Dates are replaced by day numbers ("day -29" ... "day 0" = today), and prices are
  rescaled so the first day of the season is 100. The asset is not named.
  Why: the model was trained on internet text that includes 2025 Bitcoin prices.
  If it saw "BTC, 2025-03-10, 80,000" it might remember what happened next. That
  would be lookahead through the model's memory, so we hide what would identify it.
- The wallet as two percentages: how much of the portfolio is cash and how much is
  in the asset. (Percentages are the same whatever the price scale is.)
"""

import json

import pandas as pd

WINDOW_DAYS = 30

STYLES = {
    "llm_momentum": (
        "You are a momentum trader. You believe prices that have been rising tend to keep "
        "rising for a while, and falling prices tend to keep falling. Follow the trend."
    ),
    "llm_cautious": (
        "You are a cautious trader. Your first goal is to avoid big losses. You prefer to "
        "hold little or nothing when prices swing wildly, and you never bet everything."
    ),
}

RULES = (
    "This is a simulation with fake money, for a research experiment.\n"
    "Each day you see recent daily prices for one asset and your portfolio, and you decide "
    "what to do at the next day's open.\n"
    "Answer with JSON only:\n"
    '- "action": "buy", "sell" or "hold"\n'
    '- "size": a number from 0 to 1. For buy: the fraction of your cash to spend. '
    "For sell: the fraction of your asset to sell. Use 0 for hold.\n"
    '- "confidence": a number from 0 to 1\n'
    '- "reason": one short sentence\n'
    "A risk manager may shrink or refuse your trade. Each trade costs a 0.1% fee."
)


def render_view(history: pd.DataFrame, wallet: dict, window: int = WINDOW_DAYS) -> str:
    """Turn the allowed view into the text the LLM reads. Uses only rows up to today."""
    scale = 100.0 / float(history["close"].iloc[0])       # first day of the season -> 100
    vol_scale = 100.0 / max(float(history["volume"].iloc[0]), 1e-9)
    recent = history.iloc[-window:]
    lines = ["day | open | high | low | close | volume"]
    n = len(recent)
    for i, row in enumerate(recent.itertuples(index=False)):
        day = i - (n - 1)  # today is day 0, yesterday is -1, ...
        lines.append(f"{day} | {row.open * scale:.2f} | {row.high * scale:.2f} | "
                     f"{row.low * scale:.2f} | {row.close * scale:.2f} | {row.volume * vol_scale:.1f}")

    total = wallet["cash"] + wallet["units"] * wallet["price"]
    in_asset = wallet["units"] * wallet["price"] / total if total > 0 else 0.0
    return (
        f"Prices for the last {n} days (rescaled so the first day of the season = 100; "
        f"today is day 0; {len(history)} days of the season so far):\n"
        + "\n".join(lines)
        + f"\n\nYour portfolio: {1 - in_asset:.0%} cash, {in_asset:.0%} in the asset.\n"
        "What do you do?"
    )


class LLMAgent:
    """An LLM trader. `gateway` handles the cache, the call cap and the log (arena/llm.py)."""

    def __init__(self, name: str, gateway):
        if name not in STYLES:
            raise ValueError(f"Unknown LLM agent {name!r}; choose one of {list(STYLES)}")
        self.name = name
        self.gateway = gateway
        self.system = STYLES[name] + "\n\n" + RULES

    def __call__(self, history: pd.DataFrame, wallet: dict) -> dict:
        user = render_view(history, wallet)
        today = history["date"].iloc[-1]
        text = self.gateway.ask(self.name, today, self.system, user)
        return parse_answer(text)


def parse_answer(text: str):
    """Read the LLM's JSON. If it isn't valid JSON, pass the raw text on:
    the risk manager will refuse it and log a hold, so one bad answer can't crash a season."""
    try:
        answer = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"action": None, "reason": f"unreadable answer: {str(text)[:200]!r}"}
    return answer if isinstance(answer, dict) else {"action": None, "reason": f"not an object: {answer!r}"}
