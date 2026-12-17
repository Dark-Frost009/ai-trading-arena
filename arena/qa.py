"""Q&A: ask an agent "why did you sell on 9 November 2023?" and get a grounded answer.

How it works, in order:
1. Read the question with plain rules (no AI): which agent, and which date.
2. Look up that agent's logged decision for that day (the decisions CSV from its season).
3. Collect the facts: what it asked for, what the risk manager let through, the reason it
   wrote at the time, and what the price did up to that day. Only days up to and
   including the decision day are used, so the answer can't use the future (no lookahead).
4. Write the answer from those facts with a fixed template. Same question, same answer.
5. Optional: a local model (Ollama, free) rewrites the answer in friendlier words. Its
   wording is checked: every number in it must come from the facts. If it adds a number,
   we throw its wording away and use the template answer instead. Its wording must also
   quote the agent's reason word for word: a model once turned "ETF approval imminent, but
   recent drop suggests bearish momentum" into "the ETF news suggested bearish momentum",
   which has no new numbers but changes the meaning.

Important: "why" here means the reason the agent WROTE when it decided. That is what the
log can prove. It is not a look inside the model's head.

Fake money only: this explains past simulated decisions. It is not financial advice.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from arena import fact_check
from arena.prices import load_rising_prices, read_snapshot

DISCLAIMER = "This is a fake-money experiment, not financial advice."


@dataclass
class Season:
    name: str
    decision_files: list     # decision logs written by the season scripts
    load_prices: object      # function that returns that season's verified prices


def _load_2025_prices() -> pd.DataFrame:
    df = read_snapshot()  # checks the checksum of data/btc_daily_2025.csv first
    df["date"] = pd.to_datetime(df["date"])
    return df


# The main (temperature 0) run of each season. Repeat runs are not included.
SEASONS = [
    Season("2025", ["evals/results/season_2025_decisions.csv"], _load_2025_prices),
    Season("Q4 2023", ["evals/results/week4/decisions_llm_news.csv",
                       "evals/results/week4/decisions_llm_chart.csv",
                       "evals/results/rising/temp0_decisions.csv"], load_rising_prices),
]


class QuestionNotUnderstood(ValueError):
    """The question has no agent or no date we can read, or there is no such decision."""


# ---------- 1. reading the question ----------

MONTHS = {name: i + 1 for i, name in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}
MONTHS.update({name[:3]: n for name, n in list(MONTHS.items())})
MONTHS["sept"] = 9
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))  # longest first: "june" before "jun"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
DATE_PATTERNS = [
    # (pattern, which group is year, month, day)
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), (1, 2, 3)),                     # 2023-11-09
    (re.compile(rf"\b({_MONTH})\.?\s+{_DAY},?\s+(\d{{4}})\b"), (3, 1, 2)),           # November 9th, 2023
    (re.compile(rf"\b{_DAY}\s+(?:of\s+)?({_MONTH})\.?,?\s+(\d{{4}})\b"), (3, 2, 1)),  # 9th of November 2023
]

# Words someone might say -> the agent names used in the logs. Checked in this order,
# so "rule momentum" is matched before plain "momentum".
AGENT_WORDS = [
    ("buy and hold", ["buy-and-hold"]),
    ("all cash", ["all-cash"]),
    ("rule based momentum", ["rule_momentum"]),
    ("rule momentum", ["rule_momentum"]),
    ("rule based cautious", ["rule_cautious"]),
    ("rule cautious", ["rule_cautious"]),
    ("llm momentum", ["llm_momentum"]),
    ("llm cautious", ["llm_cautious"]),
    ("news", ["llm_news"]),
    ("chart", ["llm_chart"]),
    ("momentum", ["llm_momentum", "rule_momentum"]),  # which one? decided by the date
    ("cautious", ["llm_cautious", "rule_cautious"]),
]


def _plain(text: str) -> str:
    """Lower case, '_' and '-' as spaces, 'L.L.M.' / 'l l m' as 'llm', single spaces."""
    text = text.lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"\bl\.?\s*l\.?\s*m\b\.?", "llm", text)
    return re.sub(r"\s+", " ", text)


def find_date(question: str) -> pd.Timestamp:
    text = question.lower()
    for pattern, (y, m, d) in DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            month = match.group(m)
            month = int(month) if month.isdigit() else MONTHS[month]
            try:
                return pd.Timestamp(int(match.group(y)), month, int(match.group(d)))
            except ValueError:
                raise QuestionNotUnderstood(f"'{match.group(0)}' is not a real date.") from None
    raise QuestionNotUnderstood("I couldn't find a date with a year, like 9 November 2023 or 2023-11-09.")


def find_agent_candidates(question: str) -> list:
    text = _plain(question)
    for words, agents in AGENT_WORDS:
        if re.search(rf"\b{words}\b", text):
            return agents
    raise QuestionNotUnderstood(
        "I couldn't tell which agent you mean. Try: news, chart, llm momentum, llm cautious, "
        "rule momentum, rule cautious, buy and hold or all cash.")


# ---------- 2. loading the logs ----------

def load_seasons(seasons=SEASONS, root: Path = Path(".")):
    """All decision logs in one table (with a `season` column), and each season's prices."""
    frames, prices = [], {}
    for season in seasons:
        files = [Path(root) / f for f in season.decision_files if (Path(root) / f).exists()]
        if not files:
            continue
        for f in files:
            frames.append(pd.read_csv(f).assign(season=season.name))
        prices[season.name] = season.load_prices()
    decisions = pd.concat(frames, ignore_index=True)
    decisions["date"] = pd.to_datetime(decisions["date"])
    return decisions, prices


def find_decision(question: str, decisions: pd.DataFrame) -> pd.Series:
    day = find_date(question)
    candidates = find_agent_candidates(question)
    on_day = decisions[(decisions["date"] == day) & decisions["strategy"].isin(candidates)]
    agents = sorted(on_day["strategy"].unique())
    if len(agents) > 1:
        raise QuestionNotUnderstood(f"More than one agent fits: {' or '.join(agents)}. Please say which.")
    if not agents:
        seasons = decisions[decisions["strategy"].isin(candidates)]
        if seasons.empty:
            raise QuestionNotUnderstood(f"I have no saved decisions for {' or '.join(candidates)}.")
        ranges = "; ".join(f"{g['date'].min():%Y-%m-%d} to {g['date'].max():%Y-%m-%d}"
                           for _, g in seasons.groupby("season"))
        raise QuestionNotUnderstood(f"No saved decision for {' or '.join(candidates)} on {day:%Y-%m-%d}. "
                                    f"Its seasons run: {ranges}.")
    return on_day.iloc[0]


# ---------- 3. the facts ----------

def _number(value):
    return None if value is None or pd.isna(value) else float(value)


def build_facts(row: pd.Series, season_prices: pd.DataFrame) -> dict:
    """Everything the answer may say. Uses prices up to and including the decision day only."""
    day = pd.Timestamp(row["date"])
    history = season_prices[season_prices["date"] <= day].reset_index(drop=True)  # no lookahead
    closes = history["close"].astype(float).tolist()
    reason = row.get("reason")
    reason = None if reason is None or pd.isna(reason) else str(reason)

    facts = {
        "date": f"{day:%Y-%m-%d}",
        "agent": row["strategy"],
        "season": row["season"],
        "asked_action": row["asked_action"],
        "asked_size": _number(row["asked_size"]) or 0.0,
        "confidence": _number(row.get("confidence")),
        "approved_action": row["approved_action"],
        "approved_size": _number(row["approved_size"]) or 0.0,
        "risk_note": None if pd.isna(row.get("risk_note")) else str(row["risk_note"]),
        "answer_status": row.get("answer_status") if not pd.isna(row.get("answer_status")) else "ok",
        "reason": reason,
        "close": closes[-1],
        "change_1d_pct": 100 * (closes[-1] / closes[-2] - 1) if len(closes) >= 2 else None,
        "change_7d_pct": 100 * (closes[-1] / closes[-8] - 1) if len(closes) >= 8 else None,
        "fact_check": None,
    }
    # Older logs (before answer_status existed) mark an unusable answer only by a missing
    # action and an "unreadable answer:" note. Treat those as errors too.
    if pd.isna(row["asked_action"]) or (reason or "").startswith(fact_check.UNREADABLE):
        facts["answer_status"] = "error"
    if reason and row["strategy"].startswith("llm_") and facts["answer_status"] != "error":
        facts["fact_check"] = fact_check.check_reason(reason, history)["verdict"]
    return facts


# ---------- 4. the template answer ----------

def _trade_words(action: str, size: float) -> str:
    if action == "buy":
        return f"buy Bitcoin with {size:.0%} of its cash"
    if action == "sell":
        return f"sell {size:.0%} of its Bitcoin"
    return "hold (make no trade)"


def _move(pct: float, period: str) -> str:
    return f"{'up' if pct >= 0 else 'down'} {abs(pct):.1f}% {period}"


def template_answer(facts: dict) -> str:
    parts = [f"On {facts['date']}, {facts['agent']} decided to "
             f"{_trade_words(facts['asked_action'], facts['asked_size'])}."]

    if facts["answer_status"] == "error":
        parts[0] = (f"On {facts['date']}, {facts['agent']} gave an answer that could not be used, "
                    "so it held (made no trade).")
    elif facts["risk_note"] and facts["approved_action"] == "hold":
        parts.append(f"The risk manager blocked it, so no trade was made (rule: {facts['risk_note']}).")
    elif facts["risk_note"]:
        parts.append(f"The risk manager changed that to "
                     f"{_trade_words(facts['approved_action'], facts['approved_size'])} "
                     f"(rule: {facts['risk_note']}).")
    elif facts["asked_action"] != "hold":
        parts.append("The risk manager let it through unchanged.")

    if facts["reason"] and facts["answer_status"] != "error":
        parts.append(f'Its reason, written at the time: "{facts["reason"]}"')
    elif not facts["agent"].startswith("llm_"):
        parts.append("It is a fixed rule, not an AI, so it writes no reason.")

    market = f"That day Bitcoin closed at ${facts['close']:,.2f}"
    moves = []
    if facts["change_1d_pct"] is not None:
        moves.append(_move(facts["change_1d_pct"], "from the day before"))
    if facts["change_7d_pct"] is not None:
        moves.append(_move(facts["change_7d_pct"], "over the past 7 days"))
    parts.append(market + (", " + " and ".join(moves) if moves else "") + ".")

    if facts["fact_check"]:
        parts.append(f"The fact-checker rated that reason: {facts['fact_check']}.")
        if re.search(r"\d+\.\d", facts["reason"] or ""):
            parts.append("(The agents see prices rescaled so the first day of the season is 100.)")
    return " ".join(parts)


# ---------- 5. optional friendlier wording from a local model, checked ----------

WORDING_SYSTEM = (
    "You explain one past decision of a trading bot in a fake-money experiment, for someone "
    "who is new to markets. Rewrite the given answer in 2 to 4 short, plain sentences. "
    "Use ONLY the facts in it. Copy the agent's quoted reason word for word, in quotes. "
    "Do not add any number that is not in it. Do not guess what "
    "happened later, do not predict prices, and do not give advice.")
_DATE_IN_TEXT = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUMBER_IN_TEXT = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list:
    """Every number in the text as a float, with dates like 2023-11-09 split into 2023, 11, 9."""
    found = []
    for date in _DATE_IN_TEXT.findall(text):
        found += [float(p) for p in date.split("-")]
    text = _DATE_IN_TEXT.sub(" ", text)
    return found + [float(n.replace(",", "")) for n in _NUMBER_IN_TEXT.findall(text)]


def unknown_numbers(wording: str, template: str) -> list:
    """Numbers in the model's wording that are not in the template answer (after rounding).

    "36,690" is accepted for 36,690.10 and "1%" for 1.2%: a model may round. Anything else
    is treated as made up."""
    allowed = numbers_in(template)
    bad = []
    for n in numbers_in(wording):
        if not any(abs(n - a) < 1e-9 or abs(n - round(a)) < 1e-9 or abs(n - round(a, 1)) < 1e-9
                   for a in allowed):
            bad.append(n)
    return bad


def ollama_wording(model: str = "qwen3:4b-instruct", host: str = "http://localhost:11434"):
    """A function (system, user) -> text that asks a free local model through Ollama."""
    import requests

    def ask(system: str, user: str) -> str:
        body = {"model": model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "format": {"type": "object", "properties": {"answer": {"type": "string", "maxLength": 600}},
                           "required": ["answer"]},
                "options": {"temperature": 0, "seed": 42, "num_predict": 300}}
        response = requests.post(f"{host.rstrip('/')}/api/chat", json=body, timeout=300)
        response.raise_for_status()
        return json.loads(response.json()["message"]["content"])["answer"]

    return ask


def answer_question(question: str, decisions: pd.DataFrame, prices: dict, wording=None) -> dict:
    """The full answer. `wording` is an optional function (system, user) -> text.

    Returns {"answer", "template", "facts", "wording_used", "wording_note"}."""
    row = find_decision(question, decisions)
    facts = build_facts(row, prices[row["season"]])
    template = template_answer(facts)
    result = {"answer": template, "template": template, "facts": facts,
              "wording_used": False, "wording_note": None}
    if wording is None:
        return result
    try:
        text = str(wording(WORDING_SYSTEM, f"Question: {question}\nAnswer to rewrite: {template}")).strip()
    except Exception as err:  # Ollama not running, bad JSON, timeout: keep the template answer
        result["wording_note"] = f"local model failed ({type(err).__name__}); template answer used"
        return result
    bad = unknown_numbers(text, template)
    if not text:
        result["wording_note"] = "local model gave an empty answer; template answer used"
    elif bad:
        shown = ", ".join(f"{b:g}" for b in bad)
        result["wording_note"] = f"local model added numbers not in the facts ({shown}); template answer used"
    elif facts["reason"] and facts["answer_status"] != "error" and facts["reason"] not in text:
        result["wording_note"] = "local model did not quote the agent's reason word for word; template answer used"
    else:
        result["answer"], result["wording_used"] = text, True
    return result
