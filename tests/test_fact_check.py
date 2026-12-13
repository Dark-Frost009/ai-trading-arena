"""Tests for the fact-checker. Most use the real 2025 prices; a few use small fake prices."""

import re

import pandas as pd
import pytest

from arena.agents import llm_agent
from arena.agents.llm_agent import render_view
from arena.fact_check import WINDOW_DAYS, check_reason, claimed_direction, find_numbers, scaled_window
from arena.prices import load_verified_prices
from evals.fact_check import fact_check_decisions, summary
from tests.test_replay import make_prices

WALLET = {"cash": 5000.0, "units": 0.05, "price": 100000.0}


@pytest.fixture(scope="module")
def prices():
    return load_verified_prices().reset_index(drop=True)


def upto(prices, day):
    return prices[prices["date"] <= pd.Timestamp(day)]


def rising(n=40):
    return make_prices([100 + i for i in range(n)])


# ----- the checker sees exactly the table the LLM saw -----

def test_window_matches_the_llm_agent():
    assert WINDOW_DAYS == llm_agent.WINDOW_DAYS


def test_scaled_table_matches_the_prompt_text(prices):
    history = upto(prices, "2025-06-15")
    text = render_view(history, WALLET)
    prompt_rows = [line.split(" | ") for line in text.splitlines() if re.match(r"^-?\d+ \| ", line)]
    table = scaled_window(history)
    assert len(prompt_rows) == len(table) == 30
    for printed, (_, row) in zip(prompt_rows, table.iterrows()):
        assert int(printed[0]) == row["day"]
        assert [float(x) for x in printed[1:5]] == [float(f"{row[c]:.2f}") for c in ("open", "high", "low", "close")]
        assert float(printed[5]) == float(f"{row['volume']:.1f}")


# ----- numbers -----

def test_the_real_first_answer_checks_out(prices):
    reason = "The price has risen from 98.93 to 100.00, showing upward momentum, and the trend is continuing."
    result = check_reason(reason, upto(prices, "2025-01-01"))
    assert result["verdict"] == "ok" and result["numbers_checked"] == 2 and result["wrong_numbers"] == ""
    assert result["direction_wrong"] is None   # one day of data: nothing to compare with


def test_a_made_up_price_is_caught(prices):
    result = check_reason("The close dropped to 97.50, so I sell.", upto(prices, "2025-06-15"))
    assert result["verdict"] == "wrong" and result["wrong_numbers"] == "97.50"


def test_rounded_numbers_are_accepted(prices):
    # 111.63 is day 0's close on 2025-06-15; writing 111.6 is fair rounding.
    assert check_reason("Close is 111.6 today.", upto(prices, "2025-06-15"))["wrong_numbers"] == ""


def test_a_price_seen_only_after_the_decision_day_is_wrong():
    # Day 10 jumps to 500. A reason on day 9 that quotes 500.00 can't be right: it hadn't happened.
    p = make_prices([100.0] * 10 + [500.0])
    assert check_reason("Close will be 500.00.", p.iloc[:10])["wrong_numbers"] == "500.00"


def test_percentages_counts_and_days_are_not_checked():
    kinds = [n["kind"] for n in find_numbers("Up 2.5% over 5 days, 3 green candles, day -3 and a 20-day trend")]
    assert kinds == ["percent", "day", "count", "day", "day"]
    result = check_reason("Up 2.5% over 5 days with 3 green candles.", rising())
    assert result["numbers_checked"] == 0 and result["numbers_not_checked"] == 3


def test_numbers_with_thousands_commas_are_read():
    assert find_numbers("close 83,424 is high")[0]["value"] == 83424.0


# ----- direction -----

def test_saying_down_when_prices_rose_is_caught():
    result = check_reason("Prices are falling, so I sell.", rising())
    assert result["verdict"] == "wrong" and result["direction_wrong"] is True
    assert result["close_change_1d"] > 0 and result["close_change_30d"] > 0


def test_saying_up_when_prices_rose_is_fine():
    assert check_reason("Prices keep rising.", rising())["verdict"] == "ok"


def test_saying_up_when_prices_fell_is_caught():
    falling = make_prices([200 - i for i in range(40)])
    assert check_reason("A clear uptrend.", falling)["direction_wrong"] is True


def test_a_claim_that_fits_any_of_the_three_periods_is_not_punished(prices):
    # On 2025-06-15 the close rose over 1 day and 30 days, but fell over 7 days.
    result = check_reason("The price is down this week.", upto(prices, "2025-06-15"))
    assert result["close_change_7d"] < 0 < result["close_change_1d"]
    assert result["direction_wrong"] is False and result["verdict"] == "ok"


def test_negations_and_mixed_words_are_skipped():
    assert claimed_direction("The price is not rising") is None
    assert claimed_direction("It fell yesterday but the trend is up") is None
    assert claimed_direction("Strong upward momentum") == "up"


def test_vague_or_missing_reasons_have_nothing_to_check():
    assert check_reason("Strong momentum, looks good.", rising())["verdict"] == "nothing to check"
    assert check_reason(None, rising())["verdict"] == "nothing to check"
    assert check_reason(float("nan"), rising())["verdict"] == "nothing to check"


# ----- the season script -----

def decisions_table(rows):
    return pd.DataFrame([{"date": d, "strategy": s, "reason": r} for s, d, r in rows])


def test_only_llm_agents_are_checked_and_summarised():
    p = rising()
    d = decisions_table([
        ("llm_momentum", p["date"].iloc[20], "Prices are falling."),        # wrong direction
        ("llm_momentum", p["date"].iloc[21], f"Close is {100 + 21:.2f}."),  # 121.00 -> rescaled
        ("llm_cautious", p["date"].iloc[22], "Calm, hold."),               # nothing to check
        ("rule_momentum", p["date"].iloc[22], "close 83,424 above average"),
    ])
    checked = fact_check_decisions(d, p)
    assert set(checked["strategy"]) == {"llm_momentum", "llm_cautious"}
    s = summary(checked).set_index("strategy")
    assert s.loc["llm_momentum", "reasons"] == 2 and s.loc["llm_momentum", "wrong_direction"] == 1
    assert s.loc["llm_cautious", "checked"] == 0
    assert pd.isna(s.loc["llm_cautious", "wrong_%_of_checked"])


def test_verdicts_do_not_change_when_the_future_is_deleted(prices):
    """The no-lookahead test: checking day D with the full year or with only days up to D
    must give exactly the same answer."""
    days = ["2025-02-10", "2025-06-15", "2025-11-20"]
    d = decisions_table([("llm_momentum", day, "Prices are falling, close 111.63.") for day in days])
    full = fact_check_decisions(d, prices)
    for i, day in enumerate(days):
        cut = fact_check_decisions(d.iloc[[i]], upto(prices, day))
        pd.testing.assert_frame_equal(full.iloc[[i]].reset_index(drop=True), cut)


# ----- fair treatment of special cases found in the real 2025 reasons -----

def test_broken_answers_are_checked_only_on_their_partial_reason():
    note = ("unreadable answer: '{\\n  \"action\": \"hold\",\\n  \"confidence\": 0.95,\\n  "
            "\"reason\": \"Prices are falling from 139.00 to 111.9'")
    result = check_reason(note, rising())
    assert result["from_broken_answer"] is True
    assert result["wrong_numbers"] == ""       # 0.95 is the confidence, and "111.9" was cut mid-number
    assert result["numbers_checked"] == 1      # 139.00 (the close on day 39) is checked
    assert result["direction_wrong"] is True   # "falling" is still a checkable claim


def test_broken_answer_with_no_reason_has_nothing_to_check():
    note = "unreadable answer: '{\\n  \"action\": \"hold\",\\n  \"confid'"
    assert check_reason(note, rising())["verdict"] == "nothing to check"


def test_levels_like_below_90_are_not_treated_as_quotes():
    assert find_numbers("now trading below 90 and above 85.5")[0]["kind"] == "level"
    assert check_reason("Trading below 90.", rising())["numbers_checked"] == 0


def test_the_season_start_of_100_is_a_known_number(prices):
    # The prompt says the first day of the season = 100, even when day 1 is no longer in the table.
    assert check_reason("Up from 100 to 124.13.", upto(prices, "2025-07-12"))["wrong_numbers"] == ""
