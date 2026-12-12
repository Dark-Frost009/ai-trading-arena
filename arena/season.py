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

If a risk manager is given (arena/risk.py), every decision goes through it first,
and only what it approves is traded.
"""

import math
import numbers

from dataclasses import dataclass

import pandas as pd

from arena.portfolio import DEFAULT_FEE_RATE, DEFAULT_STARTING_CASH, Portfolio
from arena.replay import ReplayEngine

ACTIONS = ("buy", "sell", "hold")


@dataclass
class SeasonResult:
    name: str
    equity: pd.DataFrame  # one row per day: date, close, value
    portfolio: Portfolio  # final state, including the trade log and fees paid


def run_season(prices: pd.DataFrame, decide, name: str = "strategy",
               starting_cash: float = DEFAULT_STARTING_CASH,
               fee_rate: float = DEFAULT_FEE_RATE, risk=None) -> SeasonResult:
    engine = ReplayEngine(prices)
    portfolio = Portfolio(starting_cash=starting_cash, fee_rate=fee_rate)
    rows = []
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
        decision = decide(engine.history(), wallet)
        if risk is not None:
            # The risk manager gets its own copy of the wallet, so an agent that
            # edited its copy cannot fool the referee.
            real_wallet = {"cash": float(portfolio.cash), "units": float(portfolio.units),
                           "price": close}
            decision = risk.review(decision, real_wallet, date)
        decision = normalize_decision(decision)  # without a risk manager, bad answers stop the season

        if engine.is_last_day():
            portfolio.sell_all(close, date)  # close out the season
            rows.append({"date": date, "close": close, "value": portfolio.value(close)})
            break

        pending = decision
        rows.append({"date": date, "close": close, "value": portfolio.value(close)})
        engine.advance()

    return SeasonResult(name, pd.DataFrame(rows), portfolio)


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
    return {"action": action, "size": float(size)}


def _carry_out(decision: dict, portfolio: Portfolio, price: float, date) -> None:
    """Trade at `price`. Asking for nothing, or for a trade with nothing to trade, is fine."""
    action = decision["action"]
    size = decision.get("size", 0.0)
    if action == "buy" and size > 0 and portfolio.cash > 0:
        portfolio.buy(price, spend=portfolio.cash * size, date=date)
    elif action == "sell" and size > 0 and portfolio.units > 0:
        portfolio.sell(price, units=portfolio.units * size, date=date)


# ---------- baselines: simple strategies the AI agents must beat ----------

def buy_and_hold(history: pd.DataFrame, wallet: dict) -> dict:
    """Decide to put all the cash into BTC on day 1 (filled at day 2's open), then do nothing."""
    if len(history) == 1:
        return {"action": "buy", "size": 1.0}
    return {"action": "hold", "size": 0.0}


if __name__ == "__main__":
    # Run buy-and-hold on the real prices and print the scorecard.
    from arena.metrics import summarize
    from arena.prices import load_verified_prices

    result = run_season(load_verified_prices(), buy_and_hold, name="buy-and-hold")
    eq = result.equity
    print(f"Season: {eq['date'].iloc[0]} to {eq['date'].iloc[-1]} ({len(eq)} days)")
    for key, value in summarize(result).items():
        print(f"  {key:>16}: {value}")
    for t in result.portfolio.trades:
        print(f"  trade: {t.action} {t.units:.6f} BTC at {t.price:,.2f} on {t.date}, fee {t.fee:.2f}")
