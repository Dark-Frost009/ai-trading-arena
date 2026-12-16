"""Draw the price chart the Chart agent looks at.

A "candlestick" chart shows one day as one candle:
- the thick body goes from the day's open to its close,
- green if it closed higher than it opened, red if lower,
- the thin line ("wick") goes from the day's low to its high.
Bars under the candles show volume (how much was traded that day).

The chart shows exactly what the price table shows the other LLM agents, as a picture:
the last 30 days up to today, nothing after (no lookahead), with the same disguise:
- the x-axis is day numbers (-29 ... 0 = today), not dates,
- prices are rescaled so the first day of the season is 100, and the asset isn't named.
So the vision model can't recognise "Bitcoin in October 2023" from the labels.

The picture is drawn the same way every time (fixed size, no timestamp in the file),
so the same day always gives the same PNG bytes, and its cached answer can be reused.
"""

import io

import matplotlib

matplotlib.use("Agg")   # draw to memory, no window (works on servers and in tests)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

WINDOW_DAYS = 30
UP, DOWN = "#2e7d32", "#c62828"


def chart_png(history: pd.DataFrame, window: int = WINDOW_DAYS) -> bytes:
    """PNG bytes of the candlestick chart for the last `window` days of `history`."""
    scale = 100.0 / float(history["close"].iloc[0])
    vol_scale = 100.0 / max(float(history["volume"].iloc[0]), 1e-9)
    recent = history.iloc[-window:].reset_index(drop=True)
    n = len(recent)
    days = [i - (n - 1) for i in range(n)]

    fig, (ax, axv) = plt.subplots(2, 1, figsize=(8, 5), dpi=100, sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    for x, row in zip(days, recent.itertuples(index=False)):
        o, h, l, c = (row.open * scale, row.high * scale, row.low * scale, row.close * scale)
        color = UP if c >= o else DOWN
        ax.vlines(x, l, h, color=color, linewidth=1)
        ax.bar(x, max(abs(c - o), 0.02), bottom=min(o, c), width=0.7, color=color)
        axv.bar(x, row.volume * vol_scale, width=0.7, color=color, alpha=0.6)
    ax.set_title(f"Daily candles, last {n} days (today = day 0). Price: first day of season = 100")
    ax.set_ylabel("price (rescaled)")
    ax.grid(alpha=0.3)
    axv.set_ylabel("volume")
    axv.set_xlabel("day")
    axv.grid(alpha=0.3)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", metadata={"Software": None})   # no version/time stamp
    plt.close(fig)
    return buffer.getvalue()
