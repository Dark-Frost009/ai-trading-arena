"""The rule-based Momentum agent (a baseline for the LLM version): "the trend is your friend".

Momentum means a price that has been going up tends to keep going up for a while,
and a price going down tends to keep going down. This agent follows that idea
with one simple rule, using a "moving average":

    The 20-day moving average is the average closing price of the last 20 days.
    It smooths out the daily noise so you can see which way the price is heading.

The rule:
- Today's close is ABOVE the 20-day average (uptrend) and we hold no BTC -> buy.
- Today's close is BELOW the 20-day average (downtrend) and we hold BTC  -> sell all.
- Anything else -> hold (we only act when the trend changes, to keep fees low).
- Fewer than 20 days of history -> hold, because we cannot compute the average yet.

It asks to buy with all its cash; the risk manager decides how much is really allowed.
Plain code, no AI model: it is free and gives the same answer every run.
It answers in the same shape an AI agent will later use:
    {"action", "size", "confidence", "reason"}
"""

import pandas as pd

LOOKBACK_DAYS = 20


def rule_momentum(history: pd.DataFrame, wallet: dict, lookback: int = LOOKBACK_DAYS) -> dict:
    if len(history) < lookback:
        return _answer("hold", 0.0, 0.0, f"only {len(history)} days of data, need {lookback}")

    close = float(history["close"].iloc[-1])
    average = float(history["close"].iloc[-lookback:].mean())
    gap = close / average - 1  # how far above (+) or below (-) the average we are
    confidence = round(min(1.0, abs(gap) * 10), 2)  # 10% away from the average = fully sure
    holding = wallet["units"] > 0

    if gap > 0 and not holding:
        return _answer("buy", 1.0, confidence,
                       f"close {close:,.0f} is {gap:.1%} above the {lookback}-day average {average:,.0f}")
    if gap < 0 and holding:
        return _answer("sell", 1.0, confidence,
                       f"close {close:,.0f} is {-gap:.1%} below the {lookback}-day average {average:,.0f}")
    return _answer("hold", 0.0, confidence, "no change in trend")


def _answer(action, size, confidence, reason) -> dict:
    return {"action": action, "size": size, "confidence": confidence, "reason": reason}
