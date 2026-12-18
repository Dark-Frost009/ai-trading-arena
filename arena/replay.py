"""The replay engine: plays back price history one day at a time.

Think of it like watching a recorded football match with a remote control.
You can press "next day", but you can never skip ahead to see the final score.

On day D, anyone asking the engine for data gets only rows up to and including D,
and only the plain price columns below. This is how we prevent "lookahead":
peeking at future prices you could not have known.
"""

import re

import duckdb
import pandas as pd

from arena.validate import validate_prices

# The only columns an agent is ever shown. Anything else in the source table
# (for example a column someone computed using future prices) is dropped here.
ALLOWED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def check_table_name(table: str) -> None:
    """Only plain names like btc_daily may go into SQL, so a name can never carry SQL code."""
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", table):
        raise ValueError(f"Not a valid table name: {table!r}")


def load_prices(db_path: str = "data/prices.duckdb", table: str = "btc_daily") -> pd.DataFrame:
    """Read the whole price table from DuckDB, oldest day first."""
    check_table_name(table)
    con = duckdb.connect(db_path, read_only=True)
    try:
        # A table name can't be passed as a "?" parameter, so it is checked above instead.
        return con.execute(f"SELECT * FROM {table} ORDER BY date").df()  # nosec B608
    finally:
        con.close()


class ReplayEngine:
    """Walks through a price table one day at a time and hides the future."""

    def __init__(self, prices: pd.DataFrame):
        validate_prices(prices)  # gaps, duplicates or bad prices stop us here, loudly

        # Keep our own private, sorted copy of only the allowed columns,
        # so nobody outside can change it and no extra column can sneak through.
        self._prices = (prices[ALLOWED_COLUMNS].sort_values("date")
                        .reset_index(drop=True).copy())
        self._today = 0  # position of "today" in the table (0 = first day)

    @property
    def current_date(self):
        """The date of today in the replay."""
        return self._prices.loc[self._today, "date"]

    @property
    def current_open(self) -> float:
        """Today's opening price. Orders decided yesterday are filled at this price."""
        return float(self._prices.loc[self._today, "open"])

    @property
    def current_close(self) -> float:
        """Today's closing price. Agents decide after seeing it; we value the wallet with it."""
        return float(self._prices.loc[self._today, "close"])

    @property
    def day_number(self) -> int:
        """1 on the first day, 2 on the second, and so on."""
        return self._today + 1

    @property
    def total_days(self) -> int:
        return len(self._prices)

    def history(self) -> pd.DataFrame:
        """Every row from the first day up to and including today. Never later.

        We return a copy, so an agent that edits the table cannot change our data.
        """
        return self._prices.iloc[: self._today + 1].copy()

    def is_last_day(self) -> bool:
        return self._today == len(self._prices) - 1

    def advance(self) -> None:
        """Move to the next day. Raises an error if we are already on the last day."""
        if self.is_last_day():
            raise StopIteration("The replay is already on its last day")
        self._today += 1
