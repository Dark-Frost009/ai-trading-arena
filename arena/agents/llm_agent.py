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

from arena.season import normalize_decision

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
    "llm_news": (
        "You are a news-driven trader. Besides the prices you also get a few recent crypto "
        "news headlines. Weigh what the news means for this asset together with the price trend."
    ),
    "llm_chart": (
        "You are a chart trader. You read a candlestick chart image of recent daily prices "
        "and volume, look for trends, support and resistance, and decide from what you see."
    ),
}

# Prompt versions. v1 is the original prompt: it stays exactly as it was, so the 2025
# season and the "before the fix" runs can still be replayed from the cache (the cache key
# includes the full prompt, so changing one word would make every old answer a miss).
# v2 is the cut-off fix: the reason must be short (25 words at most), and the decision
# fields come first, so a rambling reason can no longer push them past the token limit.
RULES_V1 = (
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

REASON_MAX_WORDS = 25

RULES_V2 = (
    "This is a simulation with fake money, for a research experiment.\n"
    "Each day you see recent daily prices for one asset and your portfolio, and you decide "
    "what to do at the next day's open.\n"
    "Answer with JSON only, with the fields in this order:\n"
    '- "action": "buy", "sell" or "hold"\n'
    '- "size": a number from 0 to 1. For buy: the fraction of your cash to spend. '
    "For sell: the fraction of your asset to sell. Use 0 for hold.\n"
    '- "confidence": a number from 0 to 1\n'
    f'- "reason": one short sentence, at most {REASON_MAX_WORDS} words. Do not repeat yourself.\n'
    "A risk manager may shrink or refuse your trade. Each trade costs a 0.1% fee."
)

PROMPT_VERSIONS = {"v1": RULES_V1, "v2": RULES_V2}
CURRENT_PROMPT = "v2"
RULES = RULES_V1  # old name, kept so existing imports still work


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


RETRY_NOTE = ("\n\nYour previous answer could not be used ({problem}). Answer again with "
              "JSON only, with all four fields, and keep the reason under "
              f"{REASON_MAX_WORDS} words.")


def answer_problem(text, done_reason=None):
    """What is wrong with an answer, in a few words, or None if it can be used.

    "Usable" means: the model finished (not cut off at the token limit), it is a JSON
    object, and action, size, confidence and reason are all there and valid."""
    if done_reason in ("length", "max_tokens"):
        return "cut off at the token limit"
    try:
        answer = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return "not valid JSON"
    if not isinstance(answer, dict):
        return "not a JSON object"
    missing = [f for f in ("action", "size", "confidence", "reason") if f not in answer]
    if missing:
        return "missing " + ", ".join(missing)
    if not str(answer["reason"]).strip():
        return "empty reason"
    try:
        normalize_decision(answer)
    except ValueError as err:
        return str(err)
    return None


class LLMAgent:
    """An LLM trader. `gateway` handles the cache, the call cap and the log (arena/llm.py).

    Every answer is checked. With prompt v2, an unusable answer (cut off, not JSON, a field
    missing or out of range) is asked again ONCE, with a note saying what was wrong. If the
    second answer is also unusable, the day is marked answer_status "error": no trade happens
    (the risk manager turns it into a hold), but the results count it as an error, not as a
    real decision to hold. Prompt v1 never retries (so old seasons replay exactly as they
    were played), but its unusable answers are still marked "error".
    answer_status is "ok" (first answer fine), "retried" (second answer fine) or "error".
    """

    def __init__(self, name: str, gateway, version: str = CURRENT_PROMPT):
        if name not in STYLES:
            raise ValueError(f"Unknown LLM agent {name!r}; choose one of {list(STYLES)}")
        if version not in PROMPT_VERSIONS:
            raise ValueError(f"Unknown prompt version {version!r}; choose one of {list(PROMPT_VERSIONS)}")
        self.name = name
        self.gateway = gateway
        self.version = version
        self.system = STYLES[name] + "\n\n" + PROMPT_VERSIONS[version]
        self.retry = version != "v1"

    def build_prompt(self, history: pd.DataFrame, wallet: dict) -> tuple:
        """(system prompt, user message) for today. Agents that see more (news) override this."""
        return self.system, render_view(history, wallet)

    def extra_meta(self) -> dict:
        """Extra fields saved with each answer (the News agent adds its defence setting)."""
        return {}

    def __call__(self, history: pd.DataFrame, wallet: dict) -> dict:
        system, user = self.build_prompt(history, wallet)
        self._images = self.images_for(history)
        today = history["date"].iloc[-1]
        meta = {"prompt_version": self.version, **self.extra_meta()}
        text, problem = self._ask(today, system, user, meta)
        if problem is None:
            return {**parse_answer(text), "answer_status": "ok"}
        if self.retry:
            first_problem = problem
            text, problem = self._ask(today, system, user + RETRY_NOTE.format(problem=problem),
                                      {**meta, "retry": 1})
            if problem is None:
                return {**parse_answer(text), "answer_status": "retried"}
            problem = f"{first_problem}; after retry: {problem}"
        return {"action": None, "answer_status": "error",
                "reason": f"LLM error ({problem}): {str(text)[:200]!r}"}

    def images_for(self, history: pd.DataFrame) -> list | None:
        """Pictures sent with the question (only the Chart agent has any)."""
        return None

    def _ask(self, today, system: str, user: str, meta: dict):
        images = getattr(self, "_images", None)
        if images:
            text = self.gateway.ask(self.name, today, system, user, meta=meta, images=images)
        else:
            text = self.gateway.ask(self.name, today, system, user, meta=meta)
        entry = getattr(self.gateway, "last_entry", None) or {}
        return text, answer_problem(text, entry.get("done_reason"))


class NewsAgent(LLMAgent):
    """The News trader: the same price view as the other LLM agents, plus the top headlines
    for today, picked by retrieval (arena/retrieval.py) and passed through the injection
    defences (arena/news_guard.py).

    `defended=False` turns the injection defences off (headlines shown as they are, only
    masked). It exists only for the before/after injection test; seasons use True.
    Every headline left out by the quarantine is kept in `self.quarantined` for the report.
    """

    def __init__(self, gateway, news, version: str = CURRENT_PROMPT, defended: bool = True,
                 retrieve_fn=None):
        super().__init__("llm_news", gateway, version)
        from arena.retrieval import retrieve

        self.news = news
        self.defended = defended
        self.retrieve = retrieve_fn or retrieve
        self.quarantined = []   # (day, headline, patterns)

    def extra_meta(self) -> dict:
        return {"news_defended": self.defended}

    def headlines_for(self, today) -> list:
        return list(self.retrieve(self.news, today)["title"])

    def build_prompt(self, history: pd.DataFrame, wallet: dict) -> tuple:
        from arena.news_guard import news_block

        today = history["date"].iloc[-1]
        text, news_rules, quarantined = news_block(self.headlines_for(today), today, self.defended)
        self.quarantined += [(str(today), h, p) for h, p in quarantined]
        view = render_view(history, wallet).removesuffix("What do you do?")
        system = self.system + ("\n\n" + news_rules if news_rules else "")
        return system, view + text + "\n\nWhat do you do?"


def render_chart_view(history: pd.DataFrame, wallet: dict) -> str:
    """The text that goes with the chart picture: no price numbers, only the wallet."""
    total = wallet["cash"] + wallet["units"] * wallet["price"]
    in_asset = wallet["units"] * wallet["price"] / total if total > 0 else 0.0
    n = min(len(history), WINDOW_DAYS)
    return (
        f"The image is a candlestick chart of the last {n} days of one asset (today is day 0; "
        f"{len(history)} days of the season so far). Prices are rescaled so the first day of "
        "the season = 100. Green candle = closed higher than it opened, red = closed lower; "
        "the bars below are volume.\n\n"
        f"Your portfolio: {1 - in_asset:.0%} cash, {in_asset:.0%} in the asset.\n"
        "What do you do?"
    )


class ChartAgent(LLMAgent):
    """The Chart trader: gets the same 30 days as a candlestick PICTURE (arena/chart.py)
    instead of a table of numbers, and answers with the same JSON. Needs a vision model
    (one that can read images), e.g. qwen3-vl:4b-instruct in Ollama."""

    def __init__(self, gateway, version: str = CURRENT_PROMPT):
        super().__init__("llm_chart", gateway, version)

    def build_prompt(self, history: pd.DataFrame, wallet: dict) -> tuple:
        return self.system, render_chart_view(history, wallet)

    def images_for(self, history: pd.DataFrame) -> list:
        from arena.chart import chart_png

        return [chart_png(history)]


def parse_answer(text: str):
    """Read the LLM's JSON. If it isn't valid JSON, pass the raw text on:
    the risk manager will refuse it and log a hold, so one bad answer can't crash a season."""
    try:
        answer = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"action": None, "reason": f"unreadable answer: {str(text)[:200]!r}"}
    return answer if isinstance(answer, dict) else {"action": None, "reason": f"not an object: {answer!r}"}
