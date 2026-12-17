"""Tests for the Q&A (arena/qa.py): reading questions, grounded answers, no lookahead,
and the check on the local model's wording."""

import pandas as pd
import pytest

from arena.qa import (QuestionNotUnderstood, answer_question, build_facts, find_agent_candidates,
                      find_date, load_seasons, template_answer, unknown_numbers)


def make_prices(n=10, start="2023-10-01"):
    days = pd.date_range(start, periods=n)
    closes = [100.0 + i for i in range(n)]  # 100, 101, ... 109
    return pd.DataFrame({"date": days, "open": closes, "high": closes, "low": closes,
                         "close": closes, "volume": [1.0] * n})


def make_decisions(rows):
    base = {"asked_size": 0.0, "confidence": None, "reason": None, "approved_size": 0.0,
            "risk_note": None, "answer_status": "ok", "season": "test"}
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["date"] = pd.to_datetime(df["date"])
    return df


SELL_ROW = {"date": "2023-10-09", "strategy": "llm_news", "asked_action": "sell", "asked_size": 0.5,
            "confidence": 0.8, "reason": "Price fell from 108.00 to 107.00; bad news.",
            "approved_action": "sell", "approved_size": 0.5}


# ---------- reading the question ----------

@pytest.mark.parametrize("text", ["2023-11-09", "November 9, 2023", "November 9th 2023",
                                  "9 November 2023", "9th of November, 2023", "Nov 9 2023", "nov. 9, 2023"])
def test_dates_in_common_spoken_and_written_forms(text):
    assert find_date(f"Why did it sell on {text}?") == pd.Timestamp(2023, 11, 9)


def test_a_date_without_a_year_is_not_guessed():
    with pytest.raises(QuestionNotUnderstood, match="year"):
        find_date("Why did it sell on November 9?")


def test_an_impossible_date_is_refused():
    with pytest.raises(QuestionNotUnderstood, match="not a real date"):
        find_date("what about 2023-02-30")


@pytest.mark.parametrize("text, expected", [
    ("why did the news agent sell", ["llm_news"]),
    ("why did the Chart agent buy", ["llm_chart"]),
    ("why did L.L.M. momentum hold", ["llm_momentum"]),
    ("why did rule-based cautious sell", ["rule_cautious"]),
    ("what did buy and hold do", ["buy-and-hold"]),
    ("why did momentum sell", ["llm_momentum", "rule_momentum"]),
])
def test_agent_names_as_people_say_them(text, expected):
    assert find_agent_candidates(text) == expected


def test_a_question_with_no_agent_says_which_names_work():
    with pytest.raises(QuestionNotUnderstood, match="news, chart"):
        find_agent_candidates("why did it sell on 2023-11-09")


def test_momentum_is_ambiguous_only_when_both_momentum_agents_traded_that_day():
    both = make_decisions([{**SELL_ROW, "strategy": "llm_momentum"}, {**SELL_ROW, "strategy": "rule_momentum"}])
    with pytest.raises(QuestionNotUnderstood, match="llm_momentum or rule_momentum"):
        answer_question("why did momentum sell on 2023-10-09", both, {"test": make_prices()})
    one = make_decisions([{**SELL_ROW, "strategy": "llm_momentum"}])
    result = answer_question("why did momentum sell on 2023-10-09", one, {"test": make_prices()})
    assert result["facts"]["agent"] == "llm_momentum"


def test_no_decision_that_day_says_when_the_season_runs():
    decisions = make_decisions([SELL_ROW])
    with pytest.raises(QuestionNotUnderstood, match="2023-10-09 to 2023-10-09"):
        answer_question("why did news sell on 2023-12-25", decisions, {"test": make_prices()})


# ---------- the answer ----------

def test_answer_quotes_the_logged_reason_and_the_real_numbers():
    result = answer_question("Why did the news agent sell on 9 October 2023?",
                             make_decisions([SELL_ROW]), {"test": make_prices()})
    answer = result["answer"]
    assert "llm_news decided to sell 50% of its Bitcoin" in answer
    assert "let it through unchanged" in answer
    assert '"Price fell from 108.00 to 107.00; bad news."' in answer
    # 2023-10-09 is day 9: close 108, day before 107, 7 days before 101.
    assert "$108.00" in answer
    assert "up 0.9% from the day before" in answer   # 108/107 - 1 = 0.93%
    assert "up 6.9% over the past 7 days" in answer  # 108/101 - 1 = 6.93%
    assert result["wording_used"] is False


def test_a_trade_the_risk_manager_shrank_or_blocked_is_explained():
    shrunk = {**SELL_ROW, "asked_action": "buy", "asked_size": 0.4, "approved_action": "buy",
              "approved_size": 0.18, "risk_note": "position limit: buy shrunk from 0.40 to 0.18"}
    answer = template_answer(build_facts(make_decisions([shrunk]).iloc[0], make_prices()))
    assert "changed that to buy Bitcoin with 18% of its cash" in answer
    assert "position limit" in answer
    blocked = {**shrunk, "approved_action": "hold", "approved_size": 0.0,
               "risk_note": "position limit: already at 75% BTC"}
    answer = template_answer(build_facts(make_decisions([blocked]).iloc[0], make_prices()))
    assert "blocked it, so no trade was made" in answer


def test_an_unusable_answer_is_reported_as_a_hold():
    broken = {**SELL_ROW, "answer_status": "error", "reason": "unreadable answer: '{\"act'",
              "approved_action": "hold", "approved_size": 0.0}
    answer = template_answer(build_facts(make_decisions([broken]).iloc[0], make_prices()))
    assert "could not be used, so it held" in answer
    assert "unreadable" not in answer


def test_no_lookahead_the_future_cannot_change_the_answer():
    """The answer for day 9 must be the same whatever happens on days 10 and later."""
    decisions = make_decisions([SELL_ROW])
    prices = make_prices(n=20)
    wild_future = prices.copy()
    later = wild_future["date"] > pd.Timestamp("2023-10-09")
    wild_future.loc[later, ["open", "high", "low", "close"]] = 999_999.0
    cut_off = prices[~later]
    question = "why did news sell on 2023-10-09"
    answers = [answer_question(question, decisions, {"test": p})["answer"]
               for p in (prices, wild_future, cut_off)]
    assert answers[0] == answers[1] == answers[2]


def test_same_question_same_answer():
    decisions, prices = make_decisions([SELL_ROW]), {"test": make_prices()}
    q = "why did news sell on 2023-10-09"
    assert answer_question(q, decisions, prices) == answer_question(q, decisions, prices)


# ---------- the local model's wording is checked ----------

def test_wording_with_only_known_numbers_is_used():
    decisions, prices = make_decisions([SELL_ROW]), {"test": make_prices()}
    reword = lambda system, user: ('On 9 October 2023 the news bot sold half its Bitcoin, at about $108. '
                                   'It said: "Price fell from 108.00 to 107.00; bad news."')
    # "9" and "2023" come from the date; "108" is the close; "half" has no digits;
    # the reason is quoted word for word.
    result = answer_question("why did news sell on 2023-10-09", decisions, prices, wording=reword)
    assert result["wording_used"] is True
    assert result["answer"].startswith("On 9 October 2023")


def test_wording_that_adds_a_number_is_thrown_away():
    decisions, prices = make_decisions([SELL_ROW]), {"test": make_prices()}
    made_up = lambda system, user: "It sold because Bitcoin was going to drop to $95 the next week."
    result = answer_question("why did news sell on 2023-10-09", decisions, prices, wording=made_up)
    assert result["wording_used"] is False
    assert result["answer"] == result["template"]
    assert "95" in result["wording_note"]


def test_a_failing_local_model_falls_back_to_the_plain_answer():
    def broken(system, user):
        raise ConnectionError("Ollama is not running")
    decisions, prices = make_decisions([SELL_ROW]), {"test": make_prices()}
    result = answer_question("why did news sell on 2023-10-09", decisions, prices, wording=broken)
    assert result["answer"] == result["template"]
    assert "ConnectionError" in result["wording_note"]


def test_rounding_is_allowed_but_other_numbers_are_not():
    template = "Bitcoin closed at $36,462.93, down 1.6% on 2023-11-13."
    assert unknown_numbers("about $36,463, down roughly 2%, on 13 November 2023", template) == []
    assert unknown_numbers("down 1.6%, so it will fall 10% more", template) == [10.0]


# ---------- the real saved logs ----------

def test_real_logs_answer_a_real_question():
    """End to end on the committed Q4 2023 News agent log and the checksummed prices."""
    decisions, prices = load_seasons()
    result = answer_question("Why did the news agent sell on 13 November 2023?", decisions, prices)
    assert "llm_news decided to sell 70% of its Bitcoin" in result["answer"]
    assert "Price declined from 133.26 to 130.26" in result["answer"]
    assert "$36,462.93" in result["answer"]


def test_a_cut_off_answer_from_an_older_log_is_reported_as_unusable():
    """The first 2025 season log has no answer_status column: a broken answer shows up as a
    missing action and an 'unreadable answer:' reason. It must not read as 'decided to hold'."""
    decisions, prices = load_seasons()
    answer = answer_question("why did llm cautious hold on 2025-07-13", decisions, prices)["answer"]
    assert "gave an answer that could not be used, so it held" in answer
    assert "unreadable" not in answer
    assert "decided to hold" not in answer


def test_wording_that_changes_the_agents_reason_is_thrown_away():
    """No new numbers, but the meaning changed: the real case we saw on the laptop."""
    decisions, prices = make_decisions([SELL_ROW]), {"test": make_prices()}
    drift = lambda system, user: "It sold 50% because the price fell from 108.00 to 107.00 and the news was good."
    result = answer_question("why did news sell on 2023-10-09", decisions, prices, wording=drift)
    assert result["wording_used"] is False
    assert result["answer"] == result["template"]
    assert "word for word" in result["wording_note"]
