"""Data checks: stop loudly if the price table is broken.

A backtest on broken data gives confident-looking but wrong numbers, so we refuse
to run instead. "Loudly" means raising an error with a clear message, never
quietly fixing or skipping rows.
"""

from datetime import date

import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close"]


def validate_prices(df: pd.DataFrame, start: date | None = None, end: date | None = None) -> None:
    """Raise ValueError if the table has gaps, duplicates or impossible prices.

    If `start` and `end` are given, the table must also cover exactly that range.
    """
    if len(df) == 0:
        raise ValueError("Price table is empty")
    missing = [c for c in ["date"] + PRICE_COLUMNS + ["volume"] if c not in df.columns]
    if missing:
        raise ValueError(f"Price table is missing columns: {missing}")

    days = pd.to_datetime(df["date"]).sort_values().reset_index(drop=True)

    duplicates = days[days.duplicated()]
    if len(duplicates) > 0:
        raise ValueError(f"Same date appears more than once: {_fmt(duplicates)}")

    # Each day should be exactly one day after the one before. Anything else is a hole.
    steps = days.diff().dropna()
    holes = steps[steps != pd.Timedelta(days=1)]
    if len(holes) > 0:
        missing_after = days[holes.index - 1]
        raise ValueError(f"Missing days after: {_fmt(missing_after)}")

    for col in PRICE_COLUMNS:
        # "not > 0" also catches NaN (a blank or broken number).
        bad = df[~(df[col] > 0)]
        if len(bad) > 0:
            raise ValueError(f"Zero, negative or blank '{col}' price on: {_fmt(bad['date'])}")
    if (df["volume"] < 0).any() or df["volume"].isna().any():
        raise ValueError("Negative or blank volume found")

    # The high is the top of the day and the low is the bottom, so these must hold.
    broken = df[(df["high"] < df[["open", "close"]].max(axis=1)) |
                (df["low"] > df[["open", "close"]].min(axis=1))]
    if len(broken) > 0:
        raise ValueError(f"High/low do not make sense on: {_fmt(broken['date'])}")

    if start is not None and days.iloc[0].date() != start:
        raise ValueError(f"Table starts on {days.iloc[0].date()}, expected {start}")
    if end is not None and days.iloc[-1].date() != end:
        raise ValueError(f"Table ends on {days.iloc[-1].date()}, expected {end}")


def _fmt(dates) -> str:
    shown = [str(pd.Timestamp(d).date()) for d in list(dates)[:5]]
    more = "" if len(dates) <= 5 else f" and {len(dates) - 5} more"
    return ", ".join(shown) + more
