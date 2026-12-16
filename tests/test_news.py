"""Tests for the news snapshot and the no-lookahead rule for headlines."""

from datetime import date

import pandas as pd
import pytest

from arena.news import clean_news, load_news, visible_on, write_news


def raw(rows):
    return pd.DataFrame(rows, columns=["published_on", "source", "title"])


def news(*stamps):
    return pd.DataFrame({"published_at": pd.to_datetime(list(stamps)), "source": "s",
                         "title": [f"headline {i}" for i in range(len(stamps))]})


# ----- no lookahead -----

def test_day_d_sees_only_headlines_stamped_before_noon_of_d():
    n = news("2023-10-04 23:00:00", "2023-10-05 11:59:59", "2023-10-05 12:00:00",
             "2023-10-05 23:30:00", "2023-10-06 01:00:00")
    seen = visible_on(n, "2023-10-05")
    assert list(seen["published_at"].astype(str)) == ["2023-10-04 23:00:00", "2023-10-05 11:59:59"]


def test_no_visible_headline_is_ever_after_the_close_on_any_day():
    stamps = pd.date_range("2023-10-01", "2023-10-10", freq="37min")
    n = news(*stamps)
    for day in pd.date_range("2023-10-01", "2023-10-09"):
        seen = visible_on(n, day)
        close = day + pd.Timedelta(days=1)
        assert (seen["published_at"] < close - pd.Timedelta(hours=12)).all()
        assert len(seen) == (n["published_at"] < close - pd.Timedelta(hours=12)).sum()


def test_a_zero_margin_allows_everything_up_to_the_close_but_not_after():
    n = news("2023-10-05 23:59:59", "2023-10-06 00:00:00")
    seen = visible_on(n, "2023-10-05", margin=pd.Timedelta(0))
    assert len(seen) == 1


# ----- cleaning and the frozen snapshot -----

def test_clean_keeps_the_period_drops_blanks_and_duplicates_and_sorts():
    df = clean_news(raw([
        ["2023-10-02 09:00:00", "CoinDesk", "Same  headline"],
        ["2023-10-01 08:00:00", "Decrypt", "Same headline"],         # earlier copy is kept
        ["2023-09-01 08:00:00", "CoinDesk", "Too early"],
        ["2024-01-01 00:00:01", "CoinDesk", "Too late"],
        ["2023-10-03 10:00:00", "CoinDesk", None],                    # no headline
        ["not a date", "CoinDesk", "Bad time"],
    ]), start=date(2023, 9, 24), end=date(2023, 12, 31))
    assert list(df["title"]) == ["Same headline"]
    assert df["source"].iloc[0] == "Decrypt"


def test_snapshot_round_trip_and_a_changed_file_is_refused(tmp_path):
    df = clean_news(raw([["2023-10-01 08:00:00", "CoinDesk", "Hello, world"]]))
    csv, sha = tmp_path / "n.csv", tmp_path / "n.csv.sha256"
    write_news(df, csv, sha)
    back = load_news(csv, sha)
    assert back["title"].iloc[0] == "Hello, world"
    assert str(back["published_at"].iloc[0]) == "2023-10-01 08:00:00"
    csv.write_text(csv.read_text().replace("Hello", "Buy now"))
    with pytest.raises(ValueError, match="has changed"):
        load_news(csv, sha)


def test_rebuilding_must_match_the_checksum_in_git(tmp_path):
    csv, sha = tmp_path / "n.csv", tmp_path / "n.csv.sha256"
    sha.write_text("0" * 64 + "  n.csv\n")
    df = clean_news(raw([["2023-10-01 08:00:00", "CoinDesk", "Hello"]]))
    with pytest.raises(ValueError, match="git says"):
        write_news(df, csv, sha)


def test_the_frozen_file_is_never_overwritten(tmp_path):
    csv, sha = tmp_path / "n.csv", tmp_path / "n.csv.sha256"
    df = clean_news(raw([["2023-10-01 08:00:00", "CoinDesk", "Hello"]]))
    write_news(df, csv, sha)
    with pytest.raises(FileExistsError):
        write_news(df, csv, sha)


def test_cleaning_twice_gives_the_same_table():
    # The download cleans the file in pieces, joins them, then cleans the whole again.
    once = clean_news(raw([["2023-10-05 10:00:00", "a", "Same headline"],
                           ["2023-10-05 09:00:00", "b", "Same headline"],
                           ["2023-10-06 08:00:00", "c", "Other"]]))
    twice = clean_news(once)
    pd.testing.assert_frame_equal(once, twice)
    assert list(twice["source"]) == ["b", "c"]
