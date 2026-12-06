"""Search the opinions for RAG.

Step 1, keyword search: BM25 ranking on the opinion_search index (SQLite FTS5) of each opinion's sentence and quotes.
Step 2, vector search: the question is embedded with the same model as the opinions, and compared with every stored opinion vector.
"""
import re

import numpy as np
import pandas as pd

from kfc_absa.database import load_vectors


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


def embedding_model(con):
    """The embedding model that made the stored vectors. Questions must be embedded with this same model."""
    return con.execute("SELECT value FROM info WHERE key = 'embedding_model'").fetchone()[0]


def vector_search(con, question, embed, k=10):
    """The k opinions closest in meaning to the question, best first.
    embed(texts) returns one unit-length vector per text, made by embedding_model(con).
    score is the cosine similarity (the dot product of two unit vectors): higher means closer in meaning, at most 1.
    Every opinion is compared (exact search); 792 vectors need no approximate index."""
    ids, matrix = load_vectors(con)
    scores = matrix @ np.asarray(embed([question]), dtype=np.float32)[0]
    top = np.argsort(-scores, kind="stable")[:k]
    found = pd.DataFrame({"opinion_id": [ids[i] for i in top], "score": scores[top].astype(float)})
    texts = pd.read_sql_query("SELECT opinion_id, opinion FROM opinions", con)
    return found.merge(texts, on="opinion_id", how="left")[["opinion_id", "opinion", "score"]]
