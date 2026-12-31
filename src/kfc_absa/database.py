"""Build the SQLite database: reviews, opinions, topics and one vector per opinion.

Tables
- reviews: one row per Google Maps review (its restaurant, stars, date, text, the reviewer's own food/service/atmosphere stars).
- opinions: one row per opinion taken from a review, with its quotes and sentiment.
- topics: the topic names and their descriptions.
- opinion_topics: which topics each opinion is filed under (an opinion can have more than one).
- opinion_vectors: the embedding of each opinion's text, for search by meaning (RAG).
- opinion_search: a keyword index (SQLite FTS5, ranked by BM25) over each opinion's sentence and quotes, for search by words (RAG).
- info: facts about how the database was built, for example the embedding model.
"""
import json
import sqlite3

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE reviews (
    review_id         INTEGER PRIMARY KEY,
    restaurant        TEXT NOT NULL,
    stars             REAL NOT NULL,
    date              TEXT NOT NULL,
    text              TEXT,
    food_stars        REAL,
    service_stars     REAL,
    atmosphere_stars  REAL
);
CREATE TABLE opinions (
    opinion_id  INTEGER PRIMARY KEY,
    review_id   INTEGER NOT NULL REFERENCES reviews(review_id),
    n           INTEGER NOT NULL,
    opinion     TEXT NOT NULL,
    quotes      TEXT NOT NULL,
    sentiment   TEXT NOT NULL CHECK (sentiment IN ('positive', 'negative', 'neutral')),
    UNIQUE (review_id, n)
);
CREATE TABLE topics (
    topic        TEXT PRIMARY KEY,
    description  TEXT NOT NULL
);
CREATE TABLE opinion_topics (
    opinion_id  INTEGER NOT NULL REFERENCES opinions(opinion_id),
    topic       TEXT NOT NULL REFERENCES topics(topic),
    PRIMARY KEY (opinion_id, topic)
);
CREATE TABLE opinion_vectors (
    opinion_id  INTEGER PRIMARY KEY REFERENCES opinions(opinion_id),
    vector      BLOB NOT NULL
);
CREATE TABLE info (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
CREATE VIRTUAL TABLE opinion_search USING fts5(
    opinion, quotes,
    content = 'opinions', content_rowid = 'opinion_id',
    tokenize = 'porter unicode61'
);
"""


def connect(path):
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def build_database(path, reviews, opinions, topics, vectors, info):
    """Write a new database at `path`. An old file at `path` is replaced.

    reviews:  DataFrame with id, restaurant, rating, iso_date, text, food, service, atmosphere.
    opinions: DataFrame with id, n, opinion, evidence (list of quotes), sentiment, aspects (list of topics).
    topics:   dict topic -> description.
    vectors:  float array, one row per opinion, in the same order as `opinions`.
    info:     dict of facts to keep, for example {"embedding_model": "..."}.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    if len(vectors) != len(opinions):
        raise ValueError(f"{len(vectors)} vectors for {len(opinions)} opinions")
    if "restaurant" not in reviews or reviews["restaurant"].isna().any() or (reviews["restaurant"].astype(str).str.strip() == "").any():
        raise ValueError("every review needs its restaurant (column 'restaurant')")
    if path.exists():
        path.unlink()

    con = connect(path)
    with con:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO topics VALUES (?, ?)", topics.items())
        con.executemany(
            "INSERT INTO reviews (review_id, restaurant, stars, date, text, food_stars, service_stars, atmosphere_stars) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(int(r.id), str(r.restaurant).strip(), float(r.rating), r.iso_date, _text(r.text), _num(r.food), _num(r.service), _num(r.atmosphere))
             for r in reviews.itertuples()])
        for opinion_id, (o, vec) in enumerate(zip(opinions.itertuples(), vectors), start=1):
            con.execute("INSERT INTO opinions VALUES (?, ?, ?, ?, ?, ?)",
                        (opinion_id, int(o.id), int(o.n), o.opinion, json.dumps(list(o.evidence), ensure_ascii=False), o.sentiment))
            con.executemany("INSERT INTO opinion_topics VALUES (?, ?)", [(opinion_id, t) for t in o.aspects])
            con.execute("INSERT INTO opinion_vectors VALUES (?, ?)", (opinion_id, vec.tobytes()))
        con.execute("INSERT INTO opinion_search(opinion_search) VALUES ('rebuild')")   # index every opinion
        con.execute("INSERT INTO info VALUES ('vector_size', ?)", (str(vectors.shape[1]),))
        con.executemany("INSERT INTO info VALUES (?, ?)", [(k, str(v)) for k, v in info.items()])
    con.close()


def restaurants(con):
    """The names of the restaurants the reviews are about, in name order."""
    return [r[0] for r in con.execute("SELECT DISTINCT restaurant FROM reviews ORDER BY restaurant")]


def load_vectors(con):
    """Return (opinion ids, matrix of vectors) in opinion_id order."""
    size = int(con.execute("SELECT value FROM info WHERE key = 'vector_size'").fetchone()[0])
    rows = con.execute("SELECT opinion_id, vector FROM opinion_vectors ORDER BY opinion_id").fetchall()
    ids = [r[0] for r in rows]
    matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), size)
    return ids, matrix


def vectors_of(con, store=None):
    """(opinion ids, matrix): the database's vectors, or store, (ids, matrix) vectors from another embedding model, checked: one row per
    id, and a vector for every opinion in the database (a store saved before opinions were added would silently miss them)."""
    if store is None:
        return load_vectors(con)
    ids, matrix = store
    if len(ids) != matrix.shape[0]:
        raise ValueError(f"the store has {len(ids)} ids but {matrix.shape[0]} vectors")
    missing = sorted(set(r[0] for r in con.execute("SELECT opinion_id FROM opinions")) - set(ids))
    if missing:
        raise ValueError(f"no stored vector for opinions {missing[:10]}{' ...' if len(missing) > 10 else ''}: "
                         "the store was saved before they were added")
    return ids, matrix


def _num(x):
    return None if pd.isna(x) else float(x)   # NaN or None -> NULL


def _text(x):
    return None if not isinstance(x, str) else x
