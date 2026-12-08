"""Search the opinions for RAG.

Step 1, keyword search: BM25 ranking on the opinion_search index (SQLite FTS5) of each opinion's sentence and quotes.
Step 2, vector search: the question is embedded with the same model as the opinions, and compared with every stored opinion vector.
Step 3, hybrid search: both result lists are merged by reciprocal rank fusion (RRF).
Step 4, rerank: a cross-encoder reads the question and each of the top hybrid results together, and puts the best answers first.

Steps 1 and 2 have two versions: SQLite (this file: FTS5 and a comparison with every stored vector) and Elasticsearch
(elastic.py: BM25 and an HNSW index). hybrid() and full_search() take either pair of searches.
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


RRF_K = 60          # the constant from the RRF paper (Cormack et al. 2009); it keeps one top rank from outweighing everything else
DEPTH = 50          # how many results each method hands to the merge


def rrf_merge(ranked_lists, rrf_k=RRF_K):
    """Reciprocal rank fusion. Each list holds ids, best first. An id gets 1 / (rrf_k + rank) from every list it is in
    (rank starts at 1), and the sums decide the merged order. Returns {id: score}, best first; ties keep first-seen order."""
    scores = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (rrf_k + rank)
    return dict(sorted(scores.items(), key=lambda kv: -kv[1]))


def hybrid(question, keyword, vector, k=10, depth=DEPTH, rrf_k=RRF_K):
    """Keyword search and vector search, `depth` results each, merged by RRF. The k best, best first.
    keyword(question, n) and vector(question, n) return opinion_id and opinion, best first: the SQLite searches in this file,
    or the Elasticsearch ones (elastic.searchers).
    keyword_rank / vector_rank show where each opinion was in the two lists (empty if that method did not find it)."""
    kw_found, vec_found = keyword(question, depth), vector(question, depth)
    kw, vec = kw_found["opinion_id"].tolist(), vec_found["opinion_id"].tolist()
    texts = dict(zip(kw_found["opinion_id"], kw_found["opinion"])) | dict(zip(vec_found["opinion_id"], vec_found["opinion"]))
    merged = list(rrf_merge([kw, vec], rrf_k).items())[:k]
    return pd.DataFrame({
        "opinion_id": [i for i, _ in merged],
        "opinion": [texts[i] for i, _ in merged],
        "score": [s for _, s in merged],
        "keyword_rank": pd.array([kw.index(i) + 1 if i in kw else None for i, _ in merged], dtype="Int64"),
        "vector_rank": pd.array([vec.index(i) + 1 if i in vec else None for i, _ in merged], dtype="Int64"),
    })


def sqlite_searchers(con, embed):
    """The two SQLite searches as functions of (question, n), for hybrid() and full_search()."""
    return (lambda question, n: keyword_search(con, question, n),
            lambda question, n: vector_search(con, question, embed, n))


def hybrid_search(con, question, embed, k=10, depth=DEPTH, rrf_k=RRF_K):
    """hybrid() over the SQLite searches."""
    return hybrid(question, *sqlite_searchers(con, embed), k=k, depth=depth, rrf_k=rrf_k)


RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATES = 30     # how many hybrid results the reranker reads


def rerank(question, found, score_pairs, k=10):
    """Reorder found opinions by a reranker, best first, and keep k.
    score_pairs(question, texts) returns one score per text: higher means the text answers the question better.
    hybrid_rank is the opinion's place before reranking."""
    scores = np.asarray(score_pairs(question, found["opinion"].tolist()), dtype=float)
    out = found[["opinion_id", "opinion"]].assign(score=scores, hybrid_rank=range(1, len(found) + 1))
    return out.sort_values("score", ascending=False, kind="stable").head(k).reset_index(drop=True)


def full_search(question, keyword, vector, score_pairs, k=10, candidates=CANDIDATES):
    """Steps 1 to 4: hybrid search finds `candidates` opinions, then the reranker keeps the k best."""
    return rerank(question, hybrid(question, keyword, vector, k=candidates), score_pairs, k)


def search(con, question, embed, score_pairs, k=10, candidates=CANDIDATES):
    """full_search() over the SQLite searches."""
    return full_search(question, *sqlite_searchers(con, embed), score_pairs, k, candidates)
