"""Tests for the read-only web API. They read the real saved 2025 results, so if
the website ever showed a different number from the repo, a test would fail."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.app import REPORTS, app, mount_ui

client = TestClient(app)


def test_health():
    assert client.get("/api/health").json() == {"status": "ok"}


def test_about_says_fake_money_and_not_advice():
    text = client.get("/api/about").json()["disclaimer"]
    assert "fake money" in text and "Not financial advice" in text


def test_leaderboard_matches_the_saved_file():
    board = client.get("/api/leaderboard").json()
    assert [row["rank"] for row in board] == sorted(row["rank"] for row in board)
    by_name = {row["strategy"]: row for row in board}
    assert by_name["buy-and-hold"]["total_return_%"] == -7.53
    assert by_name["llm_cautious"]["total_return_%"] == -1.53
    assert by_name["llm_cautious"]["beats_buy_and_hold"] is True
    assert by_name["llm_momentum"]["beats_buy_and_hold"] is False


def test_equity_has_one_value_per_day_for_every_strategy():
    data = client.get("/api/equity").json()
    assert len(data["dates"]) == 365
    assert data["dates"][0] == "2025-01-01" and data["dates"][-1] == "2025-12-31"
    assert len(data["btc_close"]) == 365
    assert "buy-and-hold" in data["series"] and "llm_cautious" in data["series"]
    for values in data["series"].values():
        assert len(values) == 365
        assert values[0] == 10000.0  # everyone starts with the same fake cash


def test_equity_last_value_matches_the_leaderboard_return():
    data = client.get("/api/equity").json()
    final = data["series"]["buy-and-hold"][-1]
    assert round((final / 10000 - 1) * 100, 2) == -7.53


def test_decisions_for_one_strategy():
    rows = client.get("/api/decisions", params={"strategy": "llm_cautious"}).json()
    assert len(rows) == 365
    assert set(rows[0]) == {"date", "asked_action", "asked_size", "confidence", "reason",
                            "approved_action", "approved_size", "risk_note"}


def test_trades_only_drops_quiet_hold_days():
    every_day = client.get("/api/decisions", params={"strategy": "llm_cautious"}).json()
    trades = client.get("/api/decisions",
                        params={"strategy": "llm_cautious", "trades_only": True}).json()
    assert 0 < len(trades) < len(every_day)
    assert all(not (r["asked_action"] == "hold" and r["approved_action"] == "hold")
               for r in trades)


def test_unknown_strategy_is_404():
    assert client.get("/api/decisions", params={"strategy": "nobody"}).status_code == 404


def test_every_listed_report_can_be_read():
    listed = client.get("/api/reports").json()
    assert {r["name"] for r in listed} == set(REPORTS)
    for r in listed:
        body = client.get(f"/api/reports/{r['name']}").json()
        assert body["markdown"].strip()


def test_report_names_cannot_reach_other_files():
    # A visitor can only pick a name from the list, never a file path.
    for bad in ["..%2F..%2FREADME.md", "../../README.md", "leaderboard_2025.md", "nope"]:
        assert client.get(f"/api/reports/{bad}").status_code == 404


def test_api_is_read_only():
    assert client.post("/api/leaderboard").status_code == 405
    assert client.delete("/api/reports/injection").status_code == 405


def test_dashboard_is_served_at_root_when_built(tmp_path):
    (tmp_path / "index.html").write_text("<h1>dashboard</h1>", encoding="utf-8")
    site = FastAPI()

    @site.get("/api/health")
    def health():
        return {"status": "ok"}

    assert mount_ui(site, tmp_path) is True
    c = TestClient(site)
    assert "dashboard" in c.get("/").text
    assert c.get("/api/health").json() == {"status": "ok"}  # the API still wins


def test_no_dashboard_folder_means_api_only(tmp_path):
    assert mount_ui(FastAPI(), tmp_path / "missing") is False
