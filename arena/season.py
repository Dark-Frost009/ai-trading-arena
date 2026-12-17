"""The season runner: plays one strategy through the whole price history.

Every trader (buy-and-hold now, AI agents later) plugs into this same loop.
Timing rule ("next-day open"): the strategy decides after day D's close, and the
trade happens at day D+1's open. That is how it would work in real life: you
cannot see today's final price and still buy at exactly that price.

Each day D the loop:
1. fills yesterday's order (if any) at today's opening price
2. shows the strategy today's history (from the replay engine, so never the future)
3. asks it for a decision: buy, sell or hold, and how much
4. writes down what the portfolio is worth at today's close

On the last day there is no tomorrow, so the last decision cannot be filled.
Instead the referee sells everything at the last close. That way every strategy
pays its exit fee and ends with plain cash, which is fair.

A strategy is just a function:
    decide(history, wallet) -> {"action": "buy" | "sell" | "hold", "size": 0.0 to 1.0}
"size" is a fraction: buy with size 0.5 spends half your cash,
sell with size 0.5 sells half your BTC (measured when the order is filled).

Every decision goes through a referee first (arena/risk.py), and only what it
approves is traded. The referee is a required argument: there is no default.
"""

import math
import numbers

from dataclasses import dataclass

import pandas as pd

from arena.portfolio import DEFAULT_FEE_RATE, DEFAULT_STARTING_CASH, Portfolio
from arena.replay import ReplayEngine

ACTIONS = ("buy", "sell", "hold")


class StopSeason(Exception):
    """Raised by an agent to stop the whole season on purpose (for example, the LLM call
    cap was reached). Unlike an ordinary crash, it is NOT turned into a hold."""


@dataclass
class SeasonResult:
    name: str
    equity: pd.DataFrame  # one row per day: date, close, value
    portfolio: Portfolio  # final state, including the trade log and fees paid
    decisions: pd.DataFrame  # one row per day: what the agent asked for and what was approved


def run_season(prices: pd.DataFrame, decide, *, risk, name: str = "strategy",
               starting_cash: float = DEFAULT_STARTING_CASH,
               fee_rate: float = DEFAULT_FEE_RATE, approver=None) -> SeasonResult:
    """Play one strategy through the season. `risk` is required: every decision goes through it.

    Use RiskManager() for agents, or NoLimits() for the buy-and-hold baseline.
    `approver` (optional, arena/approval.py): a function request -> True/False that a human
    answers. It sees each trade AFTER the risk manager, so a "yes" can't break a limit, and
    a "no" turns the trade into a hold. The decision log then gets a "human" column.
    """
    if risk is None or not hasattr(risk, "review"):
        raise TypeError("run_season needs a referee: risk=RiskManager(), or risk=NoLimits() for a baseline")
    engine = ReplayEngine(prices)
    portfolio = Portfolio(starting_cash=starting_cash, fee_rate=fee_rate)
    rows, decisions = [], []
    pending = None  # the order decided yesterday, waiting for today's open

    while True:
        date = engine.current_date
        if pending is not None:
            _carry_out(pending, portfolio, engine.current_open, date)
            pending = None

        close = engine.current_close
        # The strategy gets a copy of the past and a small summary of its wallet:
        # three plain numbers, nothing else. It never touches the real portfolio.
        wallet = {"cash": float(portfolio.cash), "units": float(portfolio.units),
                  "price": close}
        try:
            asked = decide(engine.history(), wallet)
        except StopSeason:
            raise  # a deliberate stop: never hide it as a "hold"
        except Exception as err:  # one broken day must not end the whole season
            asked = {"action": "hold", "size": 0.0,
                     "reason": f"agent crashed: {type(err).__name__}: {err}"}
        # The risk manager gets its own copy of the wallet, so an agent that
        # edited its copy cannot fool the referee.
        real_wallet = {"cash": float(portfolio.cash), "units": float(portfolio.units),
                       "price": close}
        notes_before = len(risk.log)
        decision = normalize_decision(risk.review(asked, real_wallet, date))
        risk_note = risk.log[-1].reason if len(risk.log) > notes_before else ""
        human = ""
        if approver is not None and not engine.is_last_day():  # the last day's order is never filled
            decision, human = _ask_human(approver, name, date, asked, decision, risk_note, real_wallet)
        row = _decision_row(date, asked, decision, risk_note)
        if approver is not None:
            row["human"] = human
        decisions.append(row)

        if engine.is_last_day():
            portfolio.sell_all(close, date)  # close out the season
            rows.append({"date": date, "close": close, "value": portfolio.value(close)})
            break

        pending = decision
        rows.append({"date": date, "close": close, "value": portfolio.value(close)})
        engine.advance()

    return SeasonResult(name, pd.DataFrame(rows), portfolio, pd.DataFrame(decisions))


def _ask_human(approver, name, date, asked, decision: dict, risk_note: str, wallet: dict):
    """Approval mode: returns (final decision, what the log says the human did)."""
    from arena.approval import needs_approval  # imported here to avoid a loop

    if not needs_approval(decision, risk_note, wallet):
        return decision, "forced by loss limit" if decision["action"] != "hold" else ""
    reason = asked.get("reason") if isinstance(asked, dict) else None
    request = {"date": pd.Timestamp(date), "agent": name, "decision": dict(decision),
               "reason": reason, "risk_note": risk_note, "wallet": dict(wallet)}
    if approver(request) is True:  # only a real True counts; anything else is a no
        return decision, "approved"
    return {"action": "hold", "size": 0.0}, "rejected"


def _decision_row(date, asked, approved: dict, risk_note: str) -> dict:
    """One line of the decision log. `asked` is kept as text, exactly as the agent gave it."""
    asked_dict = asked if isinstance(asked, dict) else {}
    return {"date": date,
            "asked_action": asked_dict.get("action"), "asked_size": asked_dict.get("size"),
            "confidence": asked_dict.get("confidence"), "reason": asked_dict.get("reason"),
            "approved_action": approved["action"], "approved_size": approved["size"],
            "risk_note": risk_note,
            # LLM agents say whether their answer was usable: "ok", "retried" or "error".
            # Other strategies always give a usable decision, so they count as "ok".
            "answer_status": asked_dict.get("answer_status", "ok"),
            "raw_answer": repr(asked)[:1000]}


def normalize_decision(decision) -> dict:
    """Turn an answer into a clean {"action", "size"} dict, or raise a clear ValueError.

    AI models often answer with text, so we accept small differences:
    "BUY" means "buy", and the text "0.5" means the number 0.5.
    Anything we cannot read for sure (like "half" or 1.5) is refused.
    """
    if not isinstance(decision, dict):
        raise ValueError(f"A decision must be a dict like {{'action': 'buy', 'size': 0.5}}, got {decision!r}")
    action = decision.get("action")
    if isinstance(action, str):
        action = action.strip().lower()
    if action not in ACTIONS:
        raise ValueError(f"Unknown action {decision.get('action')!r}; expected one of {ACTIONS}")

    if action in ("buy", "sell") and "size" not in decision:
        raise ValueError(f"A {action} needs a size between 0 and 1, but none was given")
    size = decision.get("size", 0.0)
    if isinstance(size, bool):  # True/False are technically numbers in Python; refuse them
        raise ValueError(f"Size must be a number between 0 and 1, got {size!r}")
    if isinstance(size, str):
        try:
            size = float(size.strip())
        except ValueError:
            raise ValueError(f"Size must be a number between 0 and 1, got the text {size!r}") from None
    if not isinstance(size, numbers.Real) or math.isnan(size):
        raise ValueError(f"Size must be a number between 0 and 1, got {size!r}")
    if not 0 <= size <= 1:
        raise ValueError(f"Size must be between 0 and 1, got {size}")

    clean = {"action": action, "size": float(size)}
    if decision.get("confidence") is not None:
        clean["confidence"] = _number_0_to_1(decision["confidence"], "Confidence")
    if decision.get("reason") is not None:
        clean["reason"] = str(decision["reason"])[:500]  # keep log lines a sensible length
    return clean


def _number_0_to_1(value, name: str) -> float:
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            raise ValueError(f"{name} must be a number between 0 and 1, got the text {value!r}") from None
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or math.isnan(value) \
            or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number between 0 and 1, got {value!r}")
    return float(value)


def _carry_out(decision: dict, portfolio: Portfolio, price: float, date) -> None:
    """Trade at `price`. Asking for nothing, or for a trade with nothing to trade, is fine."""
    action = decision["action"]
    size = decision.get("size", 0.0)
    if action == "buy" and size > 0 and portfolio.cash > 0:
        portfolio.buy(price, spend=portfolio.cash * size, date=date)
    elif action == "sell" and size > 0 and portfolio.units > 0:
        portfolio.sell(price, units=portfolio.units * size, date=date)


# ---------- baselines: simple strategies the AI agents must beat ----------

def all_cash(history: pd.DataFrame, wallet: dict) -> dict:
    """Never buy anything: keep all the cash, all season. Its return is always exactly 0%.

    Why have it? In a falling market, any strategy that holds less BTC loses less.
    Beating buy-and-hold or the random trader there can just mean "stayed in cash".
    If an agent can't beat simply doing nothing, its trading added nothing."""
    return {"action": "hold", "size": 0.0}


def buy_and_hold(history: pd.DataFrame, wallet: dict) -> dict:
    """Decide to put all the cash into BTC on day 1 (filled at day 2's open), then do nothing."""
    if len(history) == 1:
        return {"action": "buy", "size": 1.0}
    return {"action": "hold", "size": 0.0}


if __name__ == "__main__":
    # Run buy-and-hold on the real prices and print the scorecard.
    from arena.metrics import summarize
    from arena.prices import load_verified_prices

    from arena.risk import NoLimits

    result = run_season(load_verified_prices(), buy_and_hold, name="buy-and-hold", risk=NoLimits())
    eq = result.equity
    print(f"Season: {eq['date'].iloc[0]} to {eq['date'].iloc[-1]} ({len(eq)} days)")
    for key, value in summarize(result).items():
        print(f"  {key:>16}: {value}")
    for t in result.portfolio.trades:
        print(f"  trade: {t.action} {t.units:.6f} BTC at {t.price:,.2f} on {t.date}, fee {t.fee:.2f}")
