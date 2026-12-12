"""Checks on the real frozen data file kept in git (data/btc_daily_2025.csv)."""

from datetime import date

from arena.prices import SEASON_END, SEASON_START, read_snapshot


def test_real_snapshot_matches_its_checksum_and_covers_2025():
    df = read_snapshot()  # raises if the file changed, has gaps or bad prices
    assert len(df) == 365
    assert df["date"].iloc[0] == SEASON_START == date(2025, 1, 1)
    assert df["date"].iloc[-1] == SEASON_END == date(2025, 12, 31)
