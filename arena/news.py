"""News headlines for the News agent: download once, freeze, and never show the future.

Data source: a free dataset of CoinDesk / CryptoCompare crypto news (2020 to early 2025)
on Hugging Face, by maryamfakhari, licence CC BY-NC 4.0 (non-commercial use, with credit).
No account and no API key are needed. We pin one exact version of the file (REVISION),
so a later change to the dataset can't quietly change our results.

Like the prices, the news is a frozen snapshot: we keep only the headlines for the season
we test on (Q4 2023, plus one week before it), save them as a CSV and write down the
file's checksum. The headlines file itself is NOT kept in git (the licence asks us not to
redistribute it); only its checksum is, so anyone can rebuild it and prove it is the same.

No lookahead for news
---------------------
On day D the agent decides after D's close (midnight UTC at the end of D). A headline is
allowed only if it was published before that. But the dataset does not say which time
zone its timestamps use. If they were, say, New York time, a headline stamped "D 20:00"
really came out at D+1 01:00 UTC: after the close, so in the future.
So we keep a safety margin of 12 hours (US time zones, where most crypto news sites
are, are at most 10 hours behind UTC): on day D the agent only sees headlines stamped
before D 12:00. We lose half a day of news, but we never see tomorrow's.

Commands (run from the project folder, needs internet, about 360 MB download):
    python -m arena.news download
"""

import hashlib
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

DATASET = "maryamfakhari/crypto-news-coindesk-2020-2025"
REVISION = "d7bbdb7360291a81328d121080102f86258139b9"   # the exact version we used
FILE = "coindesk-crypto-news-2020-2025.csv"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{FILE}"

# Q4 2023 (the rising-market season) plus a week of earlier news for the first days.
NEWS_START = date(2023, 9, 24)
NEWS_END = date(2023, 12, 31)
RAW_PATH = Path("data/raw") / FILE               # the full download (not in git)
NEWS_PATH = Path("data/news_2023q4.csv")         # our frozen slice (not in git)
NEWS_CHECKSUM_PATH = Path("data/news_2023q4.csv.sha256")   # in git

TIMEZONE_MARGIN = timedelta(hours=12)
NEWS_COLUMNS = ["published_at", "source", "title"]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_news(raw: pd.DataFrame, start: date = NEWS_START, end: date = NEWS_END) -> pd.DataFrame:
    """Keep only what the agent needs: time, source and headline, inside [start, end].

    Rows with no time or no headline are dropped, the same headline is kept only once
    (the earliest copy), and the result is sorted by time, oldest first.
    Works on the raw download (column "published_on") and on an already-cleaned
    table (column "published_at"), so the pieces can be cleaned again after joining."""
    time_column = "published_on" if "published_on" in raw.columns else "published_at"
    df = pd.DataFrame({
        "published_at": pd.to_datetime(raw[time_column], errors="coerce"),
        "source": raw["source"].fillna("unknown").astype(str).str.strip(),
        "title": raw["title"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip(),
    })
    df = df[df["published_at"].notna() & (df["title"] != "")]
    day = df["published_at"].dt.date
    df = df[(day >= start) & (day <= end)]
    df = df.sort_values(["published_at", "title"], kind="stable")
    df = df.drop_duplicates(subset="title", keep="first")
    return df.reset_index(drop=True)[NEWS_COLUMNS]


def write_news(df: pd.DataFrame, csv_path: Path = NEWS_PATH, checksum_path: Path = NEWS_CHECKSUM_PATH,
               overwrite: bool = False) -> str:
    """Save the slice and its checksum. If a checksum is already in git, the new file must match it."""
    csv_path, checksum_path = Path(csv_path), Path(checksum_path)
    if csv_path.exists() and not overwrite:
        raise FileExistsError(f"{csv_path} already exists; the news snapshot is frozen")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["published_at"] = out["published_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(csv_path, index=False, lineterminator="\n")
    digest = file_sha256(csv_path)
    if checksum_path.exists():
        expected = checksum_path.read_text(encoding="utf-8").split()[0]
        if digest != expected:
            raise ValueError(f"Rebuilt {csv_path} has checksum {digest}, but git says {expected}")
    else:
        checksum_path.write_text(f"{digest}  {csv_path.name}\n", encoding="utf-8", newline="\n")
    return digest


def load_news(csv_path: Path = NEWS_PATH, checksum_path: Path = NEWS_CHECKSUM_PATH) -> pd.DataFrame:
    """Load the frozen headlines, but only after checking the checksum."""
    expected = Path(checksum_path).read_text(encoding="utf-8").split()[0]
    actual = file_sha256(csv_path)
    if actual != expected:
        raise ValueError(f"News snapshot {csv_path} has changed: checksum {actual}, expected {expected}")
    df = pd.read_csv(csv_path, keep_default_na=False)
    df["published_at"] = pd.to_datetime(df["published_at"])
    return df


def visible_on(news: pd.DataFrame, day, margin: timedelta = TIMEZONE_MARGIN) -> pd.DataFrame:
    """The headlines the agent may see when it decides after day `day`'s close.

    Day D's close is the start of D+1 (00:00 UTC). A headline is allowed only if
    published_at + margin is before that, i.e. stamped before D 12:00 with the 12-hour margin."""
    return news[news["published_at"] < news_cutoff(day, margin)]


def news_cutoff(day, margin: timedelta = TIMEZONE_MARGIN) -> pd.Timestamp:
    """The latest moment a headline may be stamped and still be seen on day `day` (excluded)."""
    close = pd.Timestamp(day).normalize() + pd.Timedelta(days=1)   # D's close = D+1 00:00 UTC
    return close - pd.Timedelta(margin)


# ---------- the download command ----------

def download(url: str = URL, raw_path: Path = RAW_PATH) -> None:
    import requests

    raw_path = Path(raw_path)
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url} (about 360 MB) ...")
        partial = raw_path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with partial.open("wb") as f:
                for block in response.iter_content(chunk_size=1 << 20):
                    f.write(block)
        partial.replace(raw_path)
    # Read it in pieces (it is big) and keep only the three columns we need.
    parts = [clean_news(chunk) for chunk in
             pd.read_csv(raw_path, usecols=["published_on", "source", "title"], chunksize=50_000)]
    df = clean_news(pd.concat(parts, ignore_index=True))
    digest = write_news(df)
    print(f"Saved {len(df)} headlines ({NEWS_START} to {NEWS_END}) to {NEWS_PATH}")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "") == "download":
        download()
    else:
        print("Usage: python -m arena.news download")
