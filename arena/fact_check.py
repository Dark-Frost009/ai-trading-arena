"""The fact-checker: does an LLM agent's reason match the numbers it was shown?

An LLM writes a short reason with every decision, like
    "The price has risen from 98.93 to 100.00, showing upward momentum."
Small models sometimes get this wrong: they quote a price that wasn't in the table, or
say "falling" when prices went up. This file checks two kinds of claims, in plain code
(no AI model, so it is free and gives the same verdict every time):

1. Numbers. Every price-like number in the reason must appear in the table the agent saw
   (open, high, low, close or volume of one of its last 30 days, after rescaling).
   "98.9" matches 98.93, because the agent may round; "97.50" does not.
2. Direction. If the reason says the price is going up ("rising", "uptrend", "higher"...)
   or down ("falling", "decline", "lower"...), we compare that with what really happened:
   today's close against 1 day, 7 days and 30 days ago. The claim is only called wrong
   if it disagrees with all three, so a reason about a short dip inside a rising month
   is not punished. This catches clear mistakes and lets fair readings through.

What it does NOT check (reported as "not checked", never as correct):
- percentages (like "up 2%"), small whole numbers (like "3 consecutive"), levels
  ("below 90"), and anything vague ("strong momentum", "looks risky"). A reason with nothing checkable gets the
  verdict "nothing to check".
- a reason that mixes up and down words, or says "not"/"no", for direction: too easy to
  misread with simple rules, so it is skipped.

A broken answer (cut off before its JSON was finished) is checked on the part of its
reason the model had written, and marked from_broken_answer.

The checker only uses data up to and including the decision day, the same data the agent
saw, so it can't use the future to judge the past.
"""

import re

import pandas as pd

WINDOW_DAYS = 30  # must match arena/agents/llm_agent.py WINDOW_DAYS (a test checks it)
COLUMNS = ["open", "high", "low", "close", "volume"]

UP_WORDS = {"rise", "rises", "rising", "risen", "rose", "up", "upward", "upwards", "uptrend",
            "increase", "increased", "increases", "increasing", "gain", "gains", "gained",
            "higher", "climb", "climbing", "climbed", "rally", "rallying", "bullish"}
DOWN_WORDS = {"fall", "falls", "falling", "fallen", "fell", "down", "downward", "downwards",
              "downtrend", "decrease", "decreased", "decreases", "decreasing", "decline",
              "declined", "declines", "declining", "drop", "drops", "dropped", "dropping",
              "lower", "bearish", "slide", "sliding", "slid"}
NEGATIONS = {"not", "no", "never", "isn't", "hasn't", "didn't", "doesn't", "without"}

# A number, optionally with decimals, optionally followed by "%".
NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:,\d{3})*(?:\.\d+)?)(\s*%)?")
MIN_PLAIN_NUMBER = 50  # whole numbers below this are counts ("3 days"), not prices
THRESHOLD_WORDS = ("below", "above", "under", "over", "beyond")  # "below 90" is a level, not a quote
SEASON_START = 100.0   # the prompt itself says "the first day of the season = 100"
UNREADABLE = "unreadable answer:"  # how arena/agents/llm_agent.py marks a broken answer


def scaled_window(history: pd.DataFrame, window: int = WINDOW_DAYS) -> pd.DataFrame:
    """The table the LLM saw: the last `window` days, rescaled exactly like render_view.

    Prices: season day 1 close = 100. Volume: season day 1 volume = 100."""
    scale = 100.0 / float(history["close"].iloc[0])
    vol_scale = 100.0 / max(float(history["volume"].iloc[0]), 1e-9)
    recent = history.iloc[-window:].reset_index(drop=True)
    table = pd.DataFrame({c: recent[c].astype(float) * scale for c in ["open", "high", "low", "close"]})
    table["volume"] = recent["volume"].astype(float) * vol_scale
    table.insert(0, "day", range(-(len(recent) - 1), 1))
    return table


def find_numbers(reason: str) -> list[dict]:
    """Every number in the reason, with what kind of claim it is.

    kind is "price" (checked), or "percent" / "count" / "day" (not checked)."""
    found = []
    for m in NUMBER.finditer(reason):
        text = m.group(1)
        before = reason[:m.start()].lower().rstrip()
        after = reason[m.end():].lower()
        value = float(text.replace(",", ""))
        decimals = len(text.split(".")[1]) if "." in text else 0
        if m.group(2):
            kind = "percent"
        elif before.endswith("day") or re.match(r"\s*-?\s*days?\b", after):
            kind = "day"            # "day -3", "5 days", "20-day"
        elif decimals == 0 and abs(value) < MIN_PLAIN_NUMBER:
            kind = "count"          # "3 consecutive", "2 times"
        elif before.endswith(THRESHOLD_WORDS):
            kind = "level"          # "trading below 90": a round level, not a quoted price
        else:
            kind = "price"
        found.append({"text": text, "value": value, "decimals": min(decimals, 2), "kind": kind})
    return found


def number_in_table(value: float, decimals: int, table: pd.DataFrame) -> bool:
    """True if some open/high/low/close/volume in the table rounds to the quoted number."""
    # First the numbers exactly as printed in the prompt (prices 2 decimals, volume 1),
    # then rounded the way the agent wrote its number.
    shown = [float(f"{v:.2f}") for c in ["open", "high", "low", "close"] for v in table[c]]
    shown += [float(f"{v:.1f}") for v in table["volume"]]
    shown.append(SEASON_START)
    return any(round(v, decimals) == round(value, decimals) for v in shown)


def claimed_direction(reason: str) -> str | None:
    """"up", "down", or None (no direction word, both kinds, or a negation)."""
    words = set(re.findall(r"[a-z']+", reason.lower()))
    if words & NEGATIONS:
        return None
    up, down = bool(words & UP_WORDS), bool(words & DOWN_WORDS)
    if up == down:  # neither, or both
        return None
    return "up" if up else "down"


def actual_changes(table: pd.DataFrame) -> dict:
    """Today's close minus the close 1, 7 and 30 days back (as far back as the table goes)."""
    closes = table["close"].tolist()
    if len(closes) < 2:
        return {}
    return {f"{n}d": closes[-1] - closes[-1 - min(n, len(closes) - 1)] for n in (1, 7, WINDOW_DAYS - 1)}


def reason_text(reason) -> tuple[str, bool]:
    """The text to check, and whether it came from a broken (usually cut-off) answer.

    For a broken answer the saved "reason" is an error note that contains the raw answer,
    including numbers like "confidence": 0.95. Checking that would be unfair, so we pull
    out only the partial "reason" the model had started writing (or nothing)."""
    if reason is None or (isinstance(reason, float) and pd.isna(reason)):
        return "", False
    reason = str(reason)
    if not reason.startswith(UNREADABLE):
        return reason, False
    start = re.search(r'"reason":\s*"', reason)
    if not start:
        return "", True
    rest = reason[start.end():]
    if '"' in rest:
        partial = rest.split('"')[0]  # the model finished its reason: up to the closing quote
    else:
        # Cut off mid-reason: drop the last word, which may be a half-written number
        # ("111.9" of 111.92), and the quote mark that closes the error note.
        partial = rest.rstrip("'").rsplit(" ", 1)[0]
    return partial.replace("\\n", " "), True


def check_reason(reason, history: pd.DataFrame) -> dict:
    """Fact-check one reason against the data up to (and including) its decision day."""
    reason, broken = reason_text(reason)
    table = scaled_window(history)
    numbers = find_numbers(reason)
    prices = [n for n in numbers if n["kind"] == "price"]
    wrong_numbers = [n["text"] for n in prices if not number_in_table(n["value"], n["decimals"], table)]

    direction = claimed_direction(reason)
    changes = actual_changes(table)
    direction_wrong = None  # None = not checked
    if direction and changes:
        moves = list(changes.values())
        direction_wrong = all(m < 0 for m in moves) if direction == "up" else all(m > 0 for m in moves)

    checked = len(prices) > 0 or direction_wrong is not None
    if wrong_numbers or direction_wrong:
        verdict = "wrong"
    elif checked:
        verdict = "ok"
    else:
        verdict = "nothing to check"
    return {
        "verdict": verdict,
        "from_broken_answer": broken,
        "numbers_checked": len(prices),
        "wrong_numbers": " ".join(wrong_numbers),
        "numbers_not_checked": len(numbers) - len(prices),
        "claimed_direction": direction or "",
        "direction_wrong": direction_wrong,
        "close_change_1d": round(changes.get("1d", float("nan")), 2),
        "close_change_7d": round(changes.get("7d", float("nan")), 2),
        "close_change_30d": round(changes.get(f"{WINDOW_DAYS - 1}d", float("nan")), 2),
    }
