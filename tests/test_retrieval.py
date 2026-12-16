"""Tests for headline retrieval (BM25) and that retrieval never sees the future."""

import pandas as pd

from arena.retrieval import bm25_scores, retrieve, tokenize


def news(rows):
    return pd.DataFrame({"published_at": pd.to_datetime([r[0] for r in rows]),
                         "source": "s", "title": [r[1] for r in rows]})


def test_tokenize_lowercases_and_keeps_hyphenated_words():
    assert tokenize("Bitcoin ETF sell-off, 5% DOWN!") == ["bitcoin", "etf", "sell-off", "5", "down"]


def test_rare_query_words_count_more_than_common_ones():
    docs = [tokenize(t) for t in ["crypto etf news", "crypto market news", "crypto token news",
                                  "crypto exchange news"]]
    s = bm25_scores(docs, "crypto etf")
    assert s[0] > s[1] and s[1] == s[2] == s[3] > 0


def test_retrieve_picks_relevant_recent_headlines_newest_first():
    n = news([
        ["2023-10-01 08:00", "Bitcoin ETF approval hopes grow"],        # too old (lookback 3 days)
        ["2023-10-04 08:00", "Bitcoin price surges after ETF filing"],
        ["2023-10-04 09:00", "Celebrity launches cooking show"],         # no query word
        ["2023-10-05 10:00", "SEC delays decision on bitcoin ETF"],
        ["2023-10-05 18:00", "Bitcoin crash: price falls 20%"],          # after noon of D: hidden
    ])
    got = retrieve(n, "2023-10-05", top_k=8)
    assert list(got["title"]) == ["SEC delays decision on bitcoin ETF", "Bitcoin price surges after ETF filing"]


def test_retrieve_keeps_only_top_k():
    n = news([[f"2023-10-05 0{i}:00", f"bitcoin price {'etf ' * i}"] for i in range(6)])
    got = retrieve(n, "2023-10-05", top_k=2)
    assert len(got) == 2
    assert set(got["title"]) == {"bitcoin price etf etf etf etf etf ", "bitcoin price etf etf etf etf "}


def test_retrieval_is_the_same_when_the_future_is_deleted():
    """No lookahead: what the agent sees on day D can't change if every later headline disappears."""
    stamps = pd.date_range("2023-10-01", "2023-10-12", freq="3h")
    words = ["bitcoin price", "etf sec", "crash", "rally", "miners", "fed rates"]
    n = news([[str(t), f"{words[i % 6]} story {i}"] for i, t in enumerate(stamps)])
    for day in pd.date_range("2023-10-02", "2023-10-10"):
        full = retrieve(n, day)
        cut = retrieve(n[n["published_at"] < day + pd.Timedelta(days=1)], day)
        pd.testing.assert_frame_equal(full, cut)


def test_no_news_means_an_empty_result():
    assert retrieve(news([]), "2023-10-05").empty
