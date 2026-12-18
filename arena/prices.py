"""Daily Bitcoin prices: download once, freeze as a snapshot file, load into DuckDB.

Data source: Binance's free public market-data API (no account, no API key).
Each row is one "candle": a summary of one UTC day of trading.

Why a frozen snapshot? If we re-downloaded "the last 365 days" every time, the
season would shift and every number in the README would quietly change.
So we download one fixed date range ONCE, save it as a CSV file kept in git,
and write down its checksum (a fingerprint of the file's exact bytes).
Every later run checks the fingerprint first, so a changed file is caught.

Commands (run from the project folder):
    python -m arena.prices download           # one time only, needs internet
    python -m arena.prices build              # check the snapshot, then load it into DuckDB
    python -m arena.prices download-rising    # the second, rising-market snapshot (one time only)

There are two frozen snapshots:
- 2025 (the main season): a mostly falling year.
- Q4 2023 (RISING_*): 1 Oct to 31 Dec 2023, a quarter when BTC went clearly up, used to
  check whether an agent only looks good in falling markets. It is small (92 days), so it
  is read straight from its checked CSV, with no DuckDB copy.
"""

import hashlib
import sys
from datetime import date, datetime, time, timezone
from pathlib import Path

import duckdb
import pandas as pd
import requests

from arena.replay import check_table_name
from arena.validate import validate_prices

# Binance's official market-data-only address. It needs no key and cannot place trades.
BASE_URL = "https://data-api.binance.vision/api/v3/klines"

COLUMNS = ["date", "open", "high", "low", "close", "volume", "quote_volume", "num_trades"]

# The season is frozen to this exact range (both days included).
SEASON_START = date(2025, 1, 1)
SEASON_END = date(2025, 12, 31)
SNAPSHOT_PATH = Path("data/btc_daily_2025.csv")
CHECKSUM_PATH = Path("data/btc_daily_2025.csv.sha256")
DB_PATH = "data/prices.duckdb"

# The rising-market snapshot. Chosen because BTC went from about 27,000 to about 42,300
# (+57%) with its worst fall from a high only about 7%: a clear, steady climb.
RISING_START = date(2023, 10, 1)
RISING_END = date(2023, 12, 31)
RISING_SNAPSHOT_PATH = Path("data/btc_daily_2023q4.csv")
RISING_CHECKSUM_PATH = Path("data/btc_daily_2023q4.csv.sha256")


def fetch_klines(start: date, end: date, symbol: str = "BTCUSDT") -> list:
    """Ask Binance for the daily candles from `start` to `end` (both included)."""
    start_ms = _ms(datetime.combine(start, time.min, tzinfo=timezone.utc))
    end_ms = _ms(datetime.combine(end, time.max, tzinfo=timezone.utc))
    params = {"symbol": symbol, "interval": "1d",
              "startTime": start_ms, "endTime": end_ms, "limit": 1000}
    response = requests.get(BASE_URL, params=params, timeout=30)
    response.raise_for_status()  # stop with a clear error if the request failed
    return response.json()


def klines_to_dataframe(raw: list, now: datetime | None = None) -> pd.DataFrame:
    """Turn Binance's raw lists into a clean table with one row per finished day.

    Binance sends each day as a list like:
    [open_time_ms, open, high, low, close, volume, close_time_ms, quote_volume, num_trades, ...]
    Prices arrive as text ("97000.01"), so we convert them to numbers.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    now_ms = _ms(now)

    rows = []
    for k in raw:
        close_time_ms = k[6]
        if close_time_ms >= now_ms:
            continue  # this day's candle is still changing, so we skip it
        rows.append(
            {
                "date": pd.to_datetime(k[0], unit="ms", utc=True).date(),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "quote_volume": float(k[7]),
                "num_trades": int(k[8]),
            }
        )

    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
    return df


# ---------- the frozen snapshot ----------

def file_sha256(path: Path) -> str:
    """The SHA-256 fingerprint of a file. Change one byte and it changes completely."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_snapshot(df: pd.DataFrame, csv_path: Path = SNAPSHOT_PATH,
                   checksum_path: Path = CHECKSUM_PATH, overwrite: bool = False) -> str:
    """Save the table as a CSV and record its fingerprint. Refuses to overwrite by default."""
    csv_path, checksum_path = Path(csv_path), Path(checksum_path)
    if csv_path.exists() and not overwrite:
        raise FileExistsError(f"{csv_path} already exists; the snapshot is frozen")
    validate_prices(df)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # "\n" line endings on every computer, so the fingerprint is the same on Windows too.
    df.to_csv(csv_path, index=False, lineterminator="\n")
    digest = file_sha256(csv_path)
    checksum_path.write_text(f"{digest}  {csv_path.name}\n", encoding="utf-8", newline="\n")
    return digest


def read_snapshot(csv_path: Path = SNAPSHOT_PATH, checksum_path: Path = CHECKSUM_PATH,
                  start: date | None = SEASON_START, end: date | None = SEASON_END) -> pd.DataFrame:
    """Load the snapshot, but only after checking its fingerprint and its contents."""
    expected = Path(checksum_path).read_text(encoding="utf-8").split()[0]
    actual = file_sha256(csv_path)
    if actual != expected:
        raise ValueError(f"Snapshot {csv_path} has changed: checksum {actual}, expected {expected}")
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    validate_prices(df, start=start, end=end)
    return df


def load_verified_prices(db_path: str = DB_PATH, table: str = "btc_daily") -> pd.DataFrame:
    """Load the season from DuckDB, but only if it exactly matches the frozen snapshot.

    The CSV snapshot has a checksum; the DuckDB file does not. So before a season
    starts we check the checksum of the CSV, then compare every price in DuckDB with it.
    If someone edited prices.duckdb (or it is out of date), we stop with an error.
    """
    from arena.replay import ALLOWED_COLUMNS, load_prices  # imported here to avoid a loop

    snapshot = read_snapshot()
    db = load_prices(db_path, table)
    a = snapshot[ALLOWED_COLUMNS].assign(date=pd.to_datetime(snapshot["date"]).dt.date)
    b = db[ALLOWED_COLUMNS].assign(date=pd.to_datetime(db["date"]).dt.date)
    try:
        # Exact comparison of every value (no rounding allowed); number types may differ.
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    except AssertionError:
        raise ValueError(f"{db_path} does not match the frozen snapshot {SNAPSHOT_PATH}. "
                         "Rebuild it with: python -m arena.prices build") from None
    return db


def load_rising_prices() -> pd.DataFrame:
    """The rising-market season (Q4 2023), only after checking its checksum and contents.

    Returned in the same shape as load_verified_prices: the replay columns, dates as
    timestamps, oldest day first."""
    from arena.replay import ALLOWED_COLUMNS  # imported here to avoid a loop

    df = read_snapshot(RISING_SNAPSHOT_PATH, RISING_CHECKSUM_PATH, start=RISING_START, end=RISING_END)
    df = df[ALLOWED_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def save_to_duckdb(df: pd.DataFrame, db_path: str, table: str = "btc_daily") -> None:
    """Write the table into DuckDB, replacing any older copy."""
    check_table_name(table)
    con = duckdb.connect(db_path)
    try:
        # The name was checked above; a table name can't be a "?" parameter.
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM df")  # nosec B608
    finally:
        con.close()


# ---------- commands ----------

def download(start: date = SEASON_START, end: date = SEASON_END,
             csv_path: Path = SNAPSHOT_PATH, checksum_path: Path = CHECKSUM_PATH) -> None:
    raw = fetch_klines(start, end)
    df = klines_to_dataframe(raw)
    df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
    validate_prices(df, start=start, end=end)
    digest = write_snapshot(df, csv_path, checksum_path)  # refuses to overwrite a frozen file
    print(f"Saved {len(df)} days ({start} to {end}) to {csv_path}")
    print(f"SHA-256: {digest}")


def build() -> None:
    df = read_snapshot()
    save_to_duckdb(df, DB_PATH)
    print(f"Checksum OK. Loaded {len(df)} days into {DB_PATH} (table btc_daily)")


def _ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "download":
        download()
    elif command == "download-rising":
        download(RISING_START, RISING_END, RISING_SNAPSHOT_PATH, RISING_CHECKSUM_PATH)
    elif command == "build":
        build()
    else:
        print("Usage: python -m arena.prices download | download-rising | build")
