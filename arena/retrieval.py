"""The "R" in RAG: pick the few headlines worth showing the News agent today.

RAG = Retrieval-Augmented Generation: before asking the LLM, we RETRIEVE a few relevant
pieces of text and add them to the prompt, so the model answers from them instead of
from memory. Here the pieces are news headlines.

There are about a hundred crypto headlines a day, most about other coins or companies.
A small model can't read them all, so each day we:
1. take only headlines the agent is allowed to see (arena/news.visible_on: no future),
2. keep the ones from the 3 days before the cut-off (older news is mostly priced in already),
3. score each one against a fixed question about Bitcoin's price with BM25,
4. show the top 8, newest first.

BM25 is a classic search-engine scoring formula (it is what Elasticsearch uses by default).
A headline scores higher when it contains the query words, more so for rare words
("ETF" counts for more than "crypto", which is in almost every headline), and long
headlines don't win just by being long. It needs no model, no GPU and no money, and
the same input always gives the same ranking, which keeps the cache working.
(The next step up would be embeddings: turning text into vectors so that headlines
with similar meaning match even with different words. Kept for later, on purpose.)
"""

import math
import re
from collections import Counter

import pandas as pd

from arena.news import news_cutoff, visible_on

LOOKBACK = pd.Timedelta(days=3)
TOP_K = 8
QUERY = ("bitcoin btc price rally drop crash surge falls rises etf sec approval regulation "
         "fed rates inflation market sell-off liquidation halving miners institutional demand")

_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list:
    return _WORD.findall(str(text).lower())


def bm25_scores(docs: list, query: str, k1: float = 1.5, b: float = 0.75) -> list:
    """BM25 score of each document (a list of words) for the query. Plain Python, no libraries.

    k1 limits how much repeating a word helps; b decides how much long documents are penalised."""
    n = len(docs)
    if n == 0:
        return []
    avg_len = sum(len(d) for d in docs) / n or 1.0
    df = Counter(word for d in docs for word in set(d))      # how many docs contain each word
    scores = []
    for d in docs:
        tf = Counter(d)
        score = 0.0
        for word in set(tokenize(query)):
            if word not in tf:
                continue
            idf = math.log(1 + (n - df[word] + 0.5) / (df[word] + 0.5))   # rare words count more
            f = tf[word]
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg_len))
        scores.append(score)
    return scores


def retrieve(news: pd.DataFrame, day, top_k: int = TOP_K, lookback: pd.Timedelta = LOOKBACK,
             query: str = QUERY) -> pd.DataFrame:
    """The top headlines for day `day`: visible on that day, from the last `lookback`, best first,
    then shown newest first. Headlines with no query word at all are never shown."""
    seen = visible_on(news, day)
    if seen.empty:
        return seen
    recent = seen[seen["published_at"] >= news_cutoff(day) - lookback].copy()
    recent["score"] = bm25_scores([tokenize(t) for t in recent["title"]], query)
    recent = recent[recent["score"] > 0]
    # Best score first; ties go to the newer headline, then alphabetical, so it is repeatable.
    best = recent.sort_values(["score", "published_at", "title"], ascending=[False, False, True],
                              kind="stable").head(top_k)
    return best.sort_values("published_at", ascending=False, kind="stable").reset_index(drop=True)
