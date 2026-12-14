"""Tests for the second frozen snapshot: Q4 2023, a rising quarter."""

import shutil

import pytest

from arena import prices as prices_module
from arena.prices import load_rising_prices

# ----- the frozen snapshot -----

def test_rising_snapshot_is_q4_2023_and_checksum_checked():
    p = load_rising_prices()
    assert len(p) == 92
    assert str(p["date"].iloc[0].date()) == "2023-10-01" and str(p["date"].iloc[-1].date()) == "2023-12-31"
    assert list(p.columns) == ["date", "open", "high", "low", "close", "volume"]


def test_rising_snapshot_really_went_up():
    p = load_rising_prices()
    change = p["close"].iloc[-1] / p["open"].iloc[0] - 1
    worst_fall = ((p["close"].cummax() - p["close"]) / p["close"].cummax()).max()
    assert change > 0.5          # about +57%
    assert worst_fall < 0.08     # worst fall from a high about 7%: a steady climb


def test_an_edited_rising_snapshot_is_refused(tmp_path, monkeypatch):
    csv = tmp_path / "rising.csv"
    shutil.copy(prices_module.RISING_SNAPSHOT_PATH, csv)
    shutil.copy(prices_module.RISING_CHECKSUM_PATH, tmp_path / "rising.csv.sha256")
    csv.write_text(csv.read_text(encoding="utf-8").replace("42283.58", "52283.58"))   # fake a higher last close
    monkeypatch.setattr(prices_module, "RISING_SNAPSHOT_PATH", csv)
    monkeypatch.setattr(prices_module, "RISING_CHECKSUM_PATH", tmp_path / "rising.csv.sha256")
    with pytest.raises(ValueError, match="has changed"):
        load_rising_prices()
