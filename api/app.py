"""A small read-only web API over the results we already saved.

It never runs an agent and never calls an LLM. It only reads CSV and Markdown
files from evals/results/ that are already in git, so a visit costs nothing and
the numbers on the website are exactly the numbers in the repo.

Run it on your laptop with:
    uvicorn api.app:app --reload
then open http://127.0.0.1:8000/api/health (or /docs for a clickable list).
"""

import csv
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("ARENA_RESULTS_DIR", REPO_DIR / "evals" / "results"))
# The built React dashboard (cd ui && npm run build). Optional: without it, only /api works.
UI_DIR = Path(os.environ.get("ARENA_UI_DIR", REPO_DIR / "ui" / "dist"))

DISCLAIMER = ("An experiment with fake money on historical prices. "
              "Not financial advice, and no real trades are ever placed.")

# The only report files the API will ever hand out. A visitor picks a name from
# this list; they can never send a file path, so they can't ask for other files.
REPORTS = {
    "leaderboard-2025": ("Leaderboard, 2025 (a falling year)", "leaderboard_2025.md"),
    "rising-q4-2023": ("Multi-run report, Q4 2023 (a rising quarter)", "rising/report.md"),
    "q1-2025": ("Multi-run report, Q1 2025", "q1/report.md"),
    "skill-vs-luck": ("Skill vs luck (agents vs 20 random traders)", "skill_vs_luck.md"),
    "week4-news-chart": ("News and Chart agents, repeat runs", "week4/spread.md"),
    "injection": ("Prompt-injection test (planted headlines)", "injection/report.md"),
}

app = FastAPI(title="AI Trading Arena", description=DISCLAIMER, version="1.0")


def _number(text: str):
    """'12.5' -> 12.5, 'True' -> True, '' -> None, anything else stays text."""
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text


@lru_cache(maxsize=None)
def _read_csv(name: str) -> tuple:
    """Read one results CSV once and keep it in memory (the files never change)."""
    with open(RESULTS_DIR / name, newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


@app.get("/api/health")
def health():
    """Used by Azure to check the app is up. Reads no files."""
    return {"status": "ok"}


@app.get("/api/about")
def about():
    return {
        "disclaimer": DISCLAIMER,
        "season": "BTC daily prices, 2025-01-01 to 2025-12-31, $10,000 fake start",
        "rules": [
            "No lookahead: on day D an agent only sees data up to day D.",
            "Limits live in code: max 75% in BTC, sell everything after a 20% fall.",
            "A 0.1% fee on every trade.",
        ],
    }


@app.get("/api/leaderboard")
def leaderboard():
    """The 2025 leaderboard, best return first, with the baselines in it."""
    return [{key: _number(value) for key, value in row.items()}
            for row in _read_csv("leaderboard_2025.csv")]


@app.get("/api/equity")
def equity():
    """Each strategy's fake portfolio value on every day of 2025, plus the BTC price.

    Shaped for a chart: one list of dates, and one list of values per strategy.
    """
    dates, btc_close, series = [], [], {}
    for row in _read_csv("season_2025_equity.csv"):
        name = row["strategy"]
        series.setdefault(name, []).append(round(float(row["value"]), 2))
        if name == "buy-and-hold":  # every strategy has the same dates and prices
            dates.append(row["date"])
            btc_close.append(float(row["close"]))
    return {"dates": dates, "btc_close": btc_close, "series": series}


DECISION_COLUMNS = ("date", "asked_action", "asked_size", "confidence", "reason",
                    "approved_action", "approved_size", "risk_note")


@app.get("/api/decisions")
def decisions(strategy: str, trades_only: bool = False):
    """Every day's decision for one strategy in 2025: what it asked for, its reason,
    and what the risk manager let through.

    trades_only=true skips the days it asked to hold and nothing changed.
    """
    rows = [row for row in _read_csv("season_2025_decisions.csv") if row["strategy"] == strategy]
    if not rows:
        raise HTTPException(status_code=404, detail=f"No strategy called {strategy!r}")
    out = []
    for row in rows:
        if trades_only and row["asked_action"] == "hold" and row["approved_action"] == "hold":
            continue
        item = {col: _number(row[col]) for col in DECISION_COLUMNS}
        item["date"] = row["date"]
        item["reason"] = row["reason"]
        item["risk_note"] = row["risk_note"]
        out.append(item)
    return out


@app.get("/api/reports")
def list_reports():
    return [{"name": name, "title": title} for name, (title, _) in REPORTS.items()]


@app.get("/api/reports/{name}")
def report(name: str):
    if name not in REPORTS:
        raise HTTPException(status_code=404, detail="No report with that name")
    title, filename = REPORTS[name]
    text = (RESULTS_DIR / filename).read_text(encoding="utf-8")
    return {"name": name, "title": title, "markdown": text}


def mount_ui(target: FastAPI, ui_dir: Path) -> bool:
    """Serve the built dashboard at "/" if it has been built. Mounted last, so the
    /api routes above always win. Returns True if the dashboard was found."""
    if not (ui_dir / "index.html").is_file():
        return False
    target.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
    return True


mount_ui(app, UI_DIR)
