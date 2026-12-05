"""Search the opinions for RAG.

Keyword search: BM25 ranking on the opinion_search index (SQLite FTS5) of each opinion's sentence and quotes.
"""
import re

import pandas as pd


def keyword_query(question):
    """Turn a question into an FTS5 query: its words joined with OR, each quoted so no word is read as FTS5 syntax."""
    words = re.findall(r"\w+", question.lower())
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def keyword_search(con, question, k=10):
    """The k opinions whose sentence or quotes best match the question's words, best first.
    score is FTS5's bm25(): lower (more negative) means a better match."""
    query = keyword_query(question)
    if not query:
        return pd.DataFrame(columns=["opinion_id", "opinion", "score"])
    return pd.read_sql_query(
        """SELECT o.opinion_id, o.opinion, bm25(opinion_search) AS score
           FROM opinion_search JOIN opinions o ON o.opinion_id = opinion_search.rowid
           WHERE opinion_search MATCH ? ORDER BY score LIMIT ?""",
        con, params=(query, k))
