"""The rule-based Cautious agent (a baseline for the LLM version): only holds Bitcoin when the market is calm.

"Volatility" means how wildly the price jumps around from day to day.
We measure it like this:
1. Each day's return: how much the close changed from the day before, in percent.
2. Take the last 14 of those daily returns.
3. Their standard deviation (a measure of spread) is the volatility.
   About 1% means calm days; about 4% means wild days.

Big losses usually happen in wild markets, so the rule is:
- Volatility below 2% (calm) and no BTC held     -> buy, but only with half the cash.
- Volatility above 3% (wild) and BTC held        -> sell everything.
- In between, or nothing to do                   -> hold.
The gap between 2% and 3% is a "buffer": without it, the agent would flip in and
out every time volatility wobbled around one number, paying a fee each time.

The thresholds (2%, 3%, 14 days, half the cash) were picked up front from common
sense about Bitcoin, not tuned to make the 2025 season look good.
Plain code, no AI model: free and the same answer every run.
"""

import pandas as pd

WINDOW_DAYS = 14
CALM = 0.02
WILD = 0.03
BUY_SIZE = 0.5


def volatility(history: pd.DataFrame, window: int = WINDOW_DAYS) -> float:
    """Standard deviation of the last `window` daily returns (0.02 means 2%)."""
    daily_returns = history["close"].pct_change().dropna()
    return float(daily_returns.iloc[-window:].std())


def rule_cautious(history: pd.DataFrame, wallet: dict) -> dict:
    # We need window + 1 closes to get `window` daily returns.
    if len(history) < WINDOW_DAYS + 1:
        return _answer("hold", 0.0, 0.0, f"only {len(history)} days of data, need {WINDOW_DAYS + 1}")

    vol = volatility(history)
    holding = wallet["units"] > 0

    if vol < CALM and not holding:
        confidence = round(1 - vol / CALM, 2)
        return _answer("buy", BUY_SIZE, confidence,
                       f"calm market: {WINDOW_DAYS}-day volatility {vol:.2%} is below {CALM:.0%}")
    if vol > WILD and holding:
        confidence = round(min(1.0, vol / WILD - 1), 2)
        return _answer("sell", 1.0, confidence,
                       f"wild market: {WINDOW_DAYS}-day volatility {vol:.2%} is above {WILD:.0%}")
    return _answer("hold", 0.0, 0.5, f"volatility {vol:.2%}, no change")


def _answer(action, size, confidence, reason) -> dict:
    return {"action": action, "size": size, "confidence": confidence, "reason": reason}
