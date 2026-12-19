"""Elasticsearch for RAG search: one document per opinion, keyword search (BM25) and vector search (HNSW).

SQLite stays the main copy. The Elasticsearch index is a copy made for searching, and build_index() rebuilds it from SQLite.
Start Elasticsearch with `docker compose up -d` (see docker-compose.yml).

The parts:
- mapping():        the fields and their types. Text fields are cut into words by the English analyzer (lower case, common words
                    dropped, word stems); keyword fields stay whole for exact filters; the vector field gets an HNSW index.
- documents():      one JSON document per opinion, joined from the SQLite tables: the opinion, its quotes, sentiment and topics,
                    the review's stars and date, and the stored vector.
- build_index():    delete the old index, create it with the mapping, and load every document.
- keyword_search(): BM25 over the opinion sentence and its quotes.
- vector_search():  the k nearest opinion vectors, found through the HNSW graph.
Both searches take filters (step 5, see search_filters.py). In vector search the filter goes inside the kNN request, so the graph
walk skips opinions that fail it and still returns k; filtering after the search could leave fewer than k, or none.
"""
import json

import numpy as np
import pandas as pd
from elasticsearch import Elasticsearch, helpers

from kfc_absa import search_filters
from kfc_absa.database import load_vectors

URL = "http://localhost:9200"
INDEX = "opinions"


def connect(url=URL):
    """A client for the local Elasticsearch, or a clear error if it is not running."""
    es = Elasticsearch(url, request_timeout=30)
    if not es.ping():
        raise ConnectionError(f"Elasticsearch is not reachable at {url}. Start it with: docker compose up -d")
    return es


def mapping(dims, embedding_model):
    """The index mapping. _meta keeps the embedding model, so questions are embedded with the same one.
    The vectors are kept as full floats (index type "hnsw"); by default Elasticsearch would compress them to save memory,
    which large indexes need and 792 opinions do not."""
    return {
        "_meta": {"embedding_model": embedding_model, "built_from": "SQLite (src/kfc_absa/database.py)"},
        "dynamic": "strict",
        "properties": {
            "review_id": {"type": "integer"},
            "opinion": {"type": "text", "analyzer": "english"},
            "quotes": {"type": "text", "analyzer": "english"},
            "sentiment": {"type": "keyword"},
            "topics": {"type": "keyword"},
            "stars": {"type": "float"},
            "date": {"type": "date"},
            "vector": {"type": "dense_vector", "dims": dims, "similarity": "cosine", "index_options": {"type": "hnsw"}},
        },
    }


def documents(con, store=None):
    """(opinion_id, document) for every opinion in the SQLite database, in opinion_id order.
    store: (ids, matrix) vectors from another embedding model; None uses the vectors stored in the database."""
    rows = pd.read_sql_query(
        """SELECT o.opinion_id, o.review_id, o.opinion, o.quotes, o.sentiment, r.stars, r.date
           FROM opinions o JOIN reviews r USING (review_id) ORDER BY o.opinion_id""", con)
    topics = pd.read_sql_query("SELECT opinion_id, topic FROM opinion_topics ORDER BY opinion_id, topic", con)
    topics = topics.groupby("opinion_id")["topic"].apply(list).to_dict()
    ids, matrix = store if store is not None else load_vectors(con)
    vectors = dict(zip(ids, matrix))
    missing = sorted(set(rows["opinion_id"]) - set(vectors))
    if missing:
        raise ValueError(f"no vector for opinions {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    for r in rows.itertuples(index=False):
        yield int(r.opinion_id), {
            "review_id": int(r.review_id),
            "opinion": r.opinion,
            "quotes": json.loads(r.quotes),
            "sentiment": r.sentiment,
            "topics": topics.get(r.opinion_id, []),
            "stars": float(r.stars),
            "date": r.date,
            "vector": vectors[r.opinion_id].tolist(),
        }


def build_index(es, con, index=INDEX, store=None, model=None):
    """Rebuild the index from SQLite. Returns the number of documents in it.
    store, model: vectors from another embedding model and that model's name, for a separate index (notebook 08 keeps its MiniLM
    steps in "opinions_minilm"). Both None: the vectors and model of the database."""
    if (store is None) != (model is None):
        raise ValueError("give both store and model, or neither")
    if store is None:
        dims = int(con.execute("SELECT value FROM info WHERE key = 'vector_size'").fetchone()[0])
        model = con.execute("SELECT value FROM info WHERE key = 'embedding_model'").fetchone()[0]
    else:
        dims = int(store[1].shape[1])
    docs = list(documents(con, store))      # made first, so a bad store fails before the old index is deleted
    es.indices.delete(index=index, ignore_unavailable=True)
    es.indices.create(index=index, mappings=mapping(dims, model))
    helpers.bulk(es, ({"_index": index, "_id": i, "_source": doc} for i, doc in docs))
    es.indices.refresh(index=index)
    return es.count(index=index)["count"]


def embedding_model(es, index=INDEX):
    """The embedding model that made the stored vectors, read from the index mapping."""
    return es.indices.get_mapping(index=index)[index]["mappings"]["_meta"]["embedding_model"]


def _frame(response):
    hits = response["hits"]["hits"]
    return pd.DataFrame({"opinion_id": [int(h["_id"]) for h in hits],
                         "opinion": [h["_source"]["opinion"] for h in hits],
                         "score": [float(h["_score"]) for h in hits]})


def keyword_search(es, question, k=10, index=INDEX, filters=None):
    """The k opinions whose sentence or quotes best match the question's words, best first.
    score is BM25, summed over the two fields: higher is better. Filters only remove opinions; they do not change scores."""
    query = {"multi_match": {"query": question, "fields": ["opinion", "quotes"], "type": "most_fields"}}
    clauses = search_filters.to_elastic(filters)
    if clauses:
        query = {"bool": {"must": query, "filter": clauses}}
    return _frame(es.search(index=index, query=query, size=k, source=["opinion"]))


def vector_search(es, question, embed, k=10, num_candidates=None, index=INDEX, filters=None):
    """The k opinions closest in meaning to the question, found through the HNSW graph, best first.
    num_candidates: how many candidates the graph walk keeps (more = more accurate, slower).
    score is the cosine similarity, as in rag_search.vector_search. (Elasticsearch returns (1 + cosine) / 2; it is turned back.)"""
    query_vector = np.asarray(embed([question]), dtype=np.float32)[0].tolist()
    knn = {"field": "vector", "query_vector": query_vector, "k": k, "num_candidates": num_candidates or max(100, 2 * k)}
    clauses = search_filters.to_elastic(filters)
    if clauses:
        knn["filter"] = clauses
    found = _frame(es.search(index=index, knn=knn, size=k, source=["opinion"]))
    found["score"] = 2 * found["score"] - 1
    return found


def vectors(es, index=INDEX):
    """vectors(opinion_ids) -> the stored vectors of those opinions, in that order, for MMR (rag_search.mmr).
    Elasticsearch 9 leaves vectors out of returned documents unless asked (source_exclude_vectors=False)."""
    def get(opinion_ids):
        hits = es.search(index=index, query={"ids": {"values": [str(i) for i in opinion_ids]}}, size=len(opinion_ids),
                         source=["vector"], source_exclude_vectors=False)["hits"]["hits"]
        found = {int(h["_id"]): h["_source"]["vector"] for h in hits}
        return np.array([found[i] for i in opinion_ids], dtype=np.float32)
    return get


def searchers(es, embed, index=INDEX, filters=None):
    """The two searches as functions of (question, n), for rag_search.hybrid() and rag_search.full_search(). Both use the same filters."""
    return (lambda question, n: keyword_search(es, question, n, index, filters),
            lambda question, n: vector_search(es, question, embed, n, index=index, filters=filters))
