"""Search the opinions for RAG.

Step 1, keyword search: BM25 ranking on the opinion_search index (SQLite FTS5) of each opinion's sentence and quotes.
Step 2, vector search: the question is embedded with the same model as the opinions, and compared with every stored opinion vector.
Step 3, hybrid search: both result lists are merged by reciprocal rank fusion (RRF).
Step 4, rerank: a cross-encoder reads the question and each of the top hybrid results together, and puts the best answers first.
Step 4b, MMR: from the reranked results, pick the final k one by one, each relevant but unlike the ones already picked, so the answer
step sees different points instead of one point many times.
Step 5, filters: both searches look only at the opinions that pass a filter (topic, feeling, stars, date, review ids; see
search_filters.py). The filter runs inside each search, before ranking, so each search still returns its best `n` of the opinions left.

Steps 1 and 2 have two versions: SQLite (this file: FTS5 and a comparison with every stored vector) and Elasticsearch
(elastic.py: BM25 and an HNSW index). hybrid() and full_search() take either pair of searches.
"""
import re

import numpy as np
import pandas as pd

from kfc_absa import search_filters
from kfc_absa.database import load_vectors


def keyword_query(question):
    """Turn a question into an FTS5 query: its words joined with OR, each quoted so no word is read as FTS5 syntax."""
    words = re.findall(r"\w+", question.lower())
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def keyword_search(con, question, k=10, filters=None):
    """The k opinions whose sentence or quotes best match the question's words, best first.
    score is FTS5's bm25(): lower (more negative) means a better match. filters: see search_filters.py."""
    query = keyword_query(question)
    if not query:
        return pd.DataFrame(columns=["opinion_id", "opinion", "score"])
    condition, params = search_filters.to_sql(filters)
    return pd.read_sql_query(
        f"""SELECT o.opinion_id, o.opinion, bm25(opinion_search) AS score
            FROM opinion_search JOIN opinions o ON o.opinion_id = opinion_search.rowid JOIN reviews r ON r.review_id = o.review_id
            WHERE opinion_search MATCH ? AND {condition} ORDER BY score LIMIT ?""",
        con, params=(query, *params, k))


def filtered_ids(con, filters):
    """The ids of the opinions that pass the filter, in opinion_id order."""
    condition, params = search_filters.to_sql(filters)
    return [i for (i,) in con.execute(
        f"SELECT o.opinion_id FROM opinions o JOIN reviews r ON r.review_id = o.review_id WHERE {condition} ORDER BY o.opinion_id",
        params)]


def embedding_model(con):
    """The embedding model that made the stored vectors. Questions must be embedded with this same model."""
    return con.execute("SELECT value FROM info WHERE key = 'embedding_model'").fetchone()[0]


def vector_search(con, question, embed, k=10, filters=None, store=None):
    """The k opinions closest in meaning to the question, best first.
    embed(texts) returns one unit-length vector per text, made by embedding_model(con).
    score is the cosine similarity (the dot product of two unit vectors): higher means closer in meaning, at most 1.
    Every opinion is compared (exact search); 792 vectors need no approximate index.
    filters: only opinions that pass are compared (see search_filters.py).
    store: (ids, matrix) vectors made by another embedding model, to compare models or re-run older steps (notebooks 08, 09);
    embed must be that model. None uses the vectors stored in the database."""
    ids, matrix = store if store is not None else load_vectors(con)
    if search_filters.check(filters):
        keep = set(filtered_ids(con, filters))
        rows = [i for i, opinion_id in enumerate(ids) if opinion_id in keep]
        ids, matrix = [ids[i] for i in rows], matrix[rows]
    query = np.asarray(embed([question]), dtype=np.float32)[0]
    if query.shape[0] != matrix.shape[1]:
        raise ValueError(f"the question vector has {query.shape[0]} numbers but the stored vectors have {matrix.shape[1]}: "
                         "embed must be the model that made the stored vectors")
    scores = matrix @ query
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


def sqlite_searchers(con, embed, filters=None, store=None):
    """The two SQLite searches as functions of (question, n), for hybrid() and full_search(). Both use the same filters.
    store: other vectors for the vector search (see vector_search)."""
    return (lambda question, n: keyword_search(con, question, n, filters),
            lambda question, n: vector_search(con, question, embed, n, filters, store))


def hybrid_search(con, question, embed, k=10, depth=DEPTH, rrf_k=RRF_K, filters=None, store=None):
    """hybrid() over the SQLite searches. store: other vectors for the vector search (see vector_search)."""
    return hybrid(question, *sqlite_searchers(con, embed, filters, store), k=k, depth=depth, rrf_k=rrf_k)


RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATES = 30     # how many hybrid results the reranker reads
ANSWER_K = 20       # how many opinions the answer step gets. 20, not 10: the answers cite many more right opinions (notebook 09)


def rerank(question, found, score_pairs, k=10):
    """Reorder found opinions by a reranker, best first, and keep k.
    score_pairs(question, texts) returns one score per text: higher means the text answers the question better.
    hybrid_rank is the opinion's place before reranking."""
    if found.empty:                     # a filter can leave nothing to rerank
        return pd.DataFrame(columns=["opinion_id", "opinion", "score", "hybrid_rank"])
    scores = np.asarray(score_pairs(question, found["opinion"].tolist()), dtype=float)
    out = found[["opinion_id", "opinion"]].assign(score=scores, hybrid_rank=range(1, len(found) + 1))
    return out.sort_values("score", ascending=False, kind="stable").head(k).reset_index(drop=True)


MMR_LAMBDA = 0.7    # balance in MMR: 1 = relevance only (no MMR), 0 = difference only. MMR is off by default: it lowered recall (notebook 09)


def stretch(scores):
    """Rescale scores so the best is 1 and the worst is 0, keeping their order: (score - lowest) / (highest - lowest).
    The reranker's best score changes a lot from question to question (notebook 08), so MMR uses the stretched scores.
    If all scores are equal, all become 1."""
    scores = np.asarray(scores, dtype=float)
    spread = scores.max() - scores.min() if len(scores) else 0.0
    return (scores - scores.min()) / spread if spread > 0 else np.ones(len(scores))


def mmr(found, vectors, k=10, lam=MMR_LAMBDA, stretched=True):
    """Maximal marginal relevance (Carbonell & Goldstein 1998). Pick k of the found opinions one by one; each pick is the opinion with
    the highest  lam * relevance - (1 - lam) * (its highest cosine similarity to an opinion already picked).
    found: the reranked opinions, best first, with `score` = relevance between 0 and 1 (the reranker's score).
    vectors: one unit-length vector per row of found, in the same order (the stored opinion vectors).
    stretched: use stretch(score) as the relevance (default). False uses the scores as they are.
    The returned `score` is the reranker's own score. rerank_rank is the opinion's place before MMR; similar_to_picked is its
    highest similarity to an earlier pick."""
    relevance = found["score"].to_numpy(dtype=float)
    if ((relevance < 0) | (relevance > 1)).any():
        raise ValueError("MMR needs relevance scores between 0 and 1")
    if stretched:
        relevance = stretch(relevance)
    similarity = np.asarray(vectors, dtype=float) @ np.asarray(vectors, dtype=float).T
    picked, closest, left = [], [], list(range(len(found)))
    while left and len(picked) < k:
        penalty = similarity[np.ix_(left, picked)].max(axis=1) if picked else np.zeros(len(left))
        best = int(np.argmax(lam * relevance[left] - (1 - lam) * penalty))      # ties: the higher-ranked one
        picked.append(left[best])
        closest.append(float(penalty[best]) if len(picked) > 1 else None)
        left.pop(best)
    out = found.iloc[picked].reset_index(drop=True)
    out["rerank_rank"] = [i + 1 for i in picked]
    out["similar_to_picked"] = pd.array(closest, dtype="Float64")
    return out


def sqlite_vectors(con, store=None):
    """vectors(opinion_ids) -> the stored vectors of those opinions, in that order, from SQLite (or from store: (ids, matrix))."""
    ids, matrix = store if store is not None else load_vectors(con)
    row = {opinion_id: i for i, opinion_id in enumerate(ids)}

    def vectors(opinion_ids):
        missing = [i for i in opinion_ids if i not in row]
        if missing:
            raise ValueError(f"no stored vector for opinions {missing}: the store was saved before they were added")
        return matrix[[row[i] for i in opinion_ids]]
    return vectors


def full_search(question, keyword, vector, score_pairs, k=ANSWER_K, candidates=CANDIDATES, vectors=None, lam=MMR_LAMBDA):
    """Steps 1 to 4: hybrid search finds `candidates` opinions, then the reranker keeps the k best.
    With vectors (a function: opinion ids -> their stored vectors), step 4b: the reranker orders all candidates and MMR picks k."""
    found = hybrid(question, keyword, vector, k=candidates)
    if vectors is None:
        return rerank(question, found, score_pairs, k)
    reranked = rerank(question, found, score_pairs, k=candidates)
    if reranked.empty:
        return reranked
    return mmr(reranked, vectors(reranked["opinion_id"].tolist()), k, lam)


def search(con, question, embed, score_pairs, k=ANSWER_K, candidates=CANDIDATES, diverse=False, lam=MMR_LAMBDA, filters=None,
           store=None):
    """full_search() over the SQLite searches; diverse=True adds MMR (step 4b); filters limit both searches (step 5);
    store: vectors from another embedding model (see vector_search), used by the vector search and by MMR."""
    return full_search(question, *sqlite_searchers(con, embed, filters, store), score_pairs, k, candidates,
                       vectors=sqlite_vectors(con, store) if diverse else None, lam=lam)
