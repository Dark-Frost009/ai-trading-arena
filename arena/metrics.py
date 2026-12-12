"""Scorecard numbers for a season.

All of these work on a list of daily portfolio values (the "equity curve"):
what the wallet was worth at the end of each day.
"""

import math

import pandas as pd

DAYS_PER_YEAR = 365  # crypto trades every day, weekends included


def total_return(starting_cash: float, final_value: float) -> float:
    """Gain or loss as a fraction. 10,000 -> 11,000 is 0.10, which means +10%."""
    return final_value / starting_cash - 1


def max_drawdown(values: list[float]) -> float:
    """The worst fall from a previous high, as a positive fraction.

    1,200 down to 900 is a fall of 300 from the high of 1,200, so 0.25 (25%).
    We walk through the days, remember the highest value so far (the "peak"),
    and keep the biggest drop below it.
    """
    peak = values[0]
    worst = 0.0
    for v in values:
        peak = max(peak, v)
        worst = max(worst, (peak - v) / peak)
    return worst


def daily_returns(values: list[float]) -> list[float]:
    """Each day's change in percent of the day before. [100, 110, 99] -> [0.10, -0.10]."""
    return [today / yesterday - 1 for yesterday, today in zip(values, values[1:])]


def sharpe_ratio(values: list[float]) -> float:
    """Average daily return divided by how bumpy the daily returns were, scaled to a year.

    "Bumpy" is the standard deviation: how far a typical day is from the average day.
    We assume a risk-free rate of 0 (what cash in a bank would earn), to keep it simple.
    Multiplying by sqrt(365) turns a daily figure into a yearly one, the usual convention.
    A strategy whose value never changes has no bumps, so we return 0 instead of dividing by 0.
    """
    r = pd.Series(daily_returns(values))
    if len(r) < 2 or r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * math.sqrt(DAYS_PER_YEAR))


def summarize(result) -> dict:
    """The full scorecard for one SeasonResult, rounded for reading."""
    p = result.portfolio
    # Day 1 is always plain starting cash (orders fill the next morning),
    # so the curve already starts at the starting cash and every fee shows up in it.
    values = result.equity["value"].tolist()
    return {
        "strategy": result.name,
        "start_value": round(p.starting_cash, 2),
        "final_value": round(values[-1], 2),
        "total_return_%": round(total_return(p.starting_cash, values[-1]) * 100, 2),
        "max_drawdown_%": round(max_drawdown(values) * 100, 2),
        "sharpe": round(sharpe_ratio(values), 2),
        "num_trades": len(p.trades),
        "fees_paid": round(p.fees_paid, 2),
    }
