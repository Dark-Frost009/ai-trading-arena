"""Tests for the replay engine. The most important ones prove there is no lookahead."""

from datetime import date, timedelta

import pandas as pd
import pytest

from arena.prices import save_to_duckdb
from arena.replay import ALLOWED_COLUMNS, ReplayEngine, load_prices


def make_prices(closes: list[float], start: date = date(2025, 1, 1),
                opens: list[float] | None = None) -> pd.DataFrame:
    """Build a small fake price table, one row per day. Opens equal closes unless given."""
    if opens is None:
        opens = closes
    rows = []
    for i, (open_, close) in enumerate(zip(opens, closes)):
        rows.append({
            "date": start + timedelta(days=i),
            "open": open_, "high": max(open_, close) + 1, "low": min(open_, close) - 1,
            "close": close, "volume": 10.0,
        })
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])


# ---------- basic behaviour ----------

def test_starts_on_the_first_day():
    engine = ReplayEngine(make_prices([100, 101, 102]))
    assert engine.current_date == date(2025, 1, 1)
    assert engine.current_close == 100
    assert engine.day_number == 1
    assert engine.total_days == 3


def test_advance_moves_one_day():
    engine = ReplayEngine(make_prices([100, 101, 102]))
    engine.advance()
    assert engine.current_date == date(2025, 1, 2)
    assert engine.current_close == 101


def test_cannot_advance_past_the_last_day():
    engine = ReplayEngine(make_prices([100, 101]))
    engine.advance()
    assert engine.is_last_day()
    with pytest.raises(StopIteration):
        engine.advance()


def test_unsorted_input_is_put_in_date_order():
    prices = make_prices([100, 101, 102]).iloc[::-1]  # newest first
    engine = ReplayEngine(prices)
    assert engine.current_date == date(2025, 1, 1)


def test_rejects_duplicate_dates():
    prices = make_prices([100, 101])
    prices = pd.concat([prices, prices.iloc[[0]]])
    with pytest.raises(ValueError):
        ReplayEngine(prices)


def test_rejects_empty_or_broken_tables():
    with pytest.raises(ValueError):
        ReplayEngine(make_prices([]).reindex(columns=["date", "open", "high", "low", "close", "volume"]))
    with pytest.raises(ValueError):
        ReplayEngine(make_prices([100]).drop(columns=["close"]))


# ---------- no lookahead ----------

def test_history_never_contains_a_future_date():
    """Walk the whole season and check every single day."""
    engine = ReplayEngine(make_prices([100 + i for i in range(30)]))
    while True:
        seen = engine.history()
        assert seen["date"].max() == engine.current_date
        assert (seen["date"] <= engine.current_date).all()
        assert len(seen) == engine.day_number
        if engine.is_last_day():
            break
        engine.advance()


def test_planted_future_price_stays_hidden():
    """A 'trap' test. Day 10 has an absurd price. Before day 10 nobody may see it."""
    closes = [100.0] * 20
    closes[9] = 999_999.0  # day 10
    engine = ReplayEngine(make_prices(closes))

    for _ in range(9):  # days 1 to 9
        assert 999_999.0 not in engine.history()["close"].values
        assert engine.history()["high"].max() < 999_999.0
        engine.advance()

    # Now it is day 10, so the price is allowed to appear.
    assert engine.day_number == 10
    assert 999_999.0 in engine.history()["close"].values


def test_history_is_identical_when_the_future_is_deleted():
    """The strongest lookahead test ("truncation test").

    What the engine shows on day D must be exactly the same whether or not the
    days after D exist. If anything about the future leaked in (an extra row,
    an extra column, a changed number), the two views would differ.
    """
    prices = make_prices([100 + (i * 37) % 23 for i in range(30)],
                         opens=[99 + (i * 17) % 19 for i in range(30)])
    full = ReplayEngine(prices)
    for d in range(len(prices)):
        cut = ReplayEngine(prices.iloc[: d + 1])
        while not cut.is_last_day():
            cut.advance()
        pd.testing.assert_frame_equal(full.history(), cut.history())
        assert full.current_close == cut.current_close
        assert full.current_open == cut.current_open
        if not full.is_last_day():
            full.advance()


def test_agent_only_sees_the_allowed_columns():
    """An extra column (here, one built from tomorrow's price) must never reach an agent."""
    prices = make_prices([100, 101, 102])
    prices["tomorrow_close"] = prices["close"].shift(-1)  # a planted "future" column
    engine = ReplayEngine(prices)
    for _ in range(3):
        assert list(engine.history().columns) == ALLOWED_COLUMNS
        if not engine.is_last_day():
            engine.advance()


def test_editing_history_cannot_change_the_engine():
    """If an agent edits the table it was given, the real data must stay untouched."""
    engine = ReplayEngine(make_prices([100, 101, 102]))
    seen = engine.history()
    seen.loc[0, "close"] = -1
    assert engine.history()["close"].iloc[0] == 100


def test_editing_the_original_table_cannot_change_the_engine():
    prices = make_prices([100, 101, 102])
    engine = ReplayEngine(prices)
    prices.loc[2, "close"] = 999_999.0  # someone changes the source table later
    engine.advance()
    engine.advance()
    assert engine.current_close == 102


# ---------- loading from DuckDB ----------

def test_load_prices_from_duckdb(tmp_path):
    db_path = str(tmp_path / "test.duckdb")
    save_to_duckdb(make_prices([100, 101, 102]).iloc[::-1], db_path)

    prices = load_prices(db_path)
    assert len(prices) == 3
    assert prices["close"].tolist() == [100, 101, 102]  # oldest first

    engine = ReplayEngine(prices)
    assert engine.current_close == 100


def test_table_name_check_blocks_sql_in_the_name():
    from arena.replay import check_table_name
    check_table_name("btc_daily")  # a plain name is fine
    for bad in ["btc; DROP TABLE x", "a b", "", "Robert'); --", "1abc"]:
        with pytest.raises(ValueError):
            check_table_name(bad)
