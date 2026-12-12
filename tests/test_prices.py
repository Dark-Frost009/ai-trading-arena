"""Tests run without internet: we feed in fake Binance data that we wrote by hand."""

from datetime import datetime, timezone

import duckdb

from arena.prices import klines_to_dataframe, read_snapshot, save_to_duckdb

DAY_MS = 24 * 60 * 60 * 1000
START_MS = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def fake_kline(day_index: int, close: float) -> list:
    """Build one fake candle in the same shape Binance sends."""
    open_ms = START_MS + day_index * DAY_MS
    close_ms = open_ms + DAY_MS - 1
    return [open_ms, "100.0", str(close + 5), "95.0", str(close), "12.5",
            close_ms, "1250.0", 300, "6.0", "600.0", "0"]


def test_converts_text_to_numbers_and_dates():
    raw = [fake_kline(0, 101.0), fake_kline(1, 102.0)]
    now = datetime(2025, 1, 10, tzinfo=timezone.utc)
    df = klines_to_dataframe(raw, now=now)

    assert list(df.columns) == ["date", "open", "high", "low", "close",
                                "volume", "quote_volume", "num_trades"]
    assert len(df) == 2
    assert str(df["date"].iloc[0]) == "2025-01-01"
    assert df["close"].iloc[1] == 102.0  # a number, not the text "102.0"


def test_unfinished_day_is_dropped():
    # "now" is midday on Jan 3, so the Jan 3 candle is still forming and must be skipped.
    raw = [fake_kline(0, 101.0), fake_kline(1, 102.0), fake_kline(2, 103.0)]
    now = datetime(2025, 1, 3, 12, 0, tzinfo=timezone.utc)
    df = klines_to_dataframe(raw, now=now)

    assert len(df) == 2
    assert str(df["date"].iloc[-1]) == "2025-01-02"


def test_rows_are_sorted_and_unique():
    raw = [fake_kline(1, 102.0), fake_kline(0, 101.0), fake_kline(1, 102.0)]
    now = datetime(2025, 1, 10, tzinfo=timezone.utc)
    df = klines_to_dataframe(raw, now=now)

    assert df["date"].is_monotonic_increasing
    assert df["date"].is_unique


def test_high_and_low_make_sense():
    raw = [fake_kline(i, 100.0 + i) for i in range(5)]
    now = datetime(2025, 1, 10, tzinfo=timezone.utc)
    df = klines_to_dataframe(raw, now=now)

    # The high must be the top of the day and the low the bottom.
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()


def test_save_and_read_back_from_duckdb(tmp_path):
    raw = [fake_kline(i, 100.0 + i) for i in range(3)]
    now = datetime(2025, 1, 10, tzinfo=timezone.utc)
    df = klines_to_dataframe(raw, now=now)

    db_path = str(tmp_path / "test.duckdb")
    save_to_duckdb(df, db_path)

    con = duckdb.connect(db_path)
    count = con.execute("SELECT COUNT(*) FROM btc_daily").fetchone()[0]
    last_close = con.execute("SELECT close FROM btc_daily ORDER BY date DESC LIMIT 1").fetchone()[0]
    con.close()

    assert count == 3
    assert last_close == 102.0


# ---------- the frozen snapshot ----------

import pytest

from arena.prices import read_snapshot, write_snapshot


def _snapshot(tmp_path):
    raw = [fake_kline(i, 100.0 + i) for i in range(5)]
    df = klines_to_dataframe(raw, now=datetime(2025, 1, 10, tzinfo=timezone.utc))
    csv, sha = tmp_path / "snap.csv", tmp_path / "snap.csv.sha256"
    write_snapshot(df, csv, sha)
    return df, csv, sha


def test_snapshot_round_trip(tmp_path):
    df, csv, sha = _snapshot(tmp_path)
    back = read_snapshot(csv, sha, start=None, end=None)
    assert back["date"].tolist() == df["date"].tolist()
    assert back["close"].tolist() == df["close"].tolist()


def test_changed_snapshot_is_caught(tmp_path):
    _, csv, sha = _snapshot(tmp_path)
    csv.write_bytes(csv.read_bytes().replace(b"104.0", b"105.0", 1))  # someone edits one price
    with pytest.raises(ValueError, match="has changed"):
        read_snapshot(csv, sha, start=None, end=None)


def test_snapshot_is_never_overwritten_by_accident(tmp_path):
    df, csv, sha = _snapshot(tmp_path)
    with pytest.raises(FileExistsError):
        write_snapshot(df, csv, sha)


# ---------- the season refuses an edited database ----------

def test_verified_load_accepts_a_fresh_build(tmp_path):
    from arena.prices import load_verified_prices
    db = str(tmp_path / "prices.duckdb")
    save_to_duckdb(read_snapshot(), db)
    assert len(load_verified_prices(db)) == 365


def test_verified_load_refuses_an_edited_database(tmp_path):
    import duckdb
    from arena.prices import load_verified_prices
    db = str(tmp_path / "prices.duckdb")
    save_to_duckdb(read_snapshot(), db)
    con = duckdb.connect(db)
    con.execute("UPDATE btc_daily SET close = close * 1.01 WHERE date = DATE '2025-06-01'")
    con.close()
    with pytest.raises(ValueError, match="does not match the frozen snapshot"):
        load_verified_prices(db)


def test_verified_load_refuses_a_database_with_a_missing_day(tmp_path):
    import duckdb
    from arena.prices import load_verified_prices
    db = str(tmp_path / "prices.duckdb")
    save_to_duckdb(read_snapshot(), db)
    con = duckdb.connect(db)
    con.execute("DELETE FROM btc_daily WHERE date = DATE '2025-12-31'")
    con.close()
    with pytest.raises(ValueError):
        load_verified_prices(db)
