"""Tests for the database build. Reviews and opinions here are made up."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from kfc_absa.database import build_database, connect, load_vectors, restaurants

REVIEWS = pd.DataFrame([
    {"id": 1, "restaurant": "Place A", "rating": 2.0, "iso_date": "2026-01-05T10:00:00Z", "text": "Cold fries, nice staff.", "food": 2.0, "service": 4.0, "atmosphere": None},
    {"id": 2, "restaurant": "Place A", "rating": 5.0, "iso_date": "2026-02-07T12:00:00Z", "text": None, "food": None, "service": None, "atmosphere": None},
])
OPINIONS = pd.DataFrame([
    {"id": 1, "n": 1, "opinion": "The fries were cold.", "evidence": ["Cold fries"], "sentiment": "negative", "aspects": ["Food"]},
    {"id": 1, "n": 2, "opinion": "The staff were nice.", "evidence": ["nice staff"], "sentiment": "positive", "aspects": ["Service", "Overall"]},
])
TOPICS = {"Food": "The food.", "Service": "The staff.", "Overall": "The whole visit."}
VECTORS = np.array([[1, 0, 0], [0, 0.6, 0.8]], dtype=np.float32)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    build_database(path, REVIEWS, OPINIONS, TOPICS, VECTORS, {"embedding_model": "made-up"})
    con = connect(path)
    yield con
    con.close()


def test_every_table_gets_its_rows(db):
    count = lambda t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    assert [count(t) for t in ("reviews", "opinions", "topics", "opinion_topics", "opinion_vectors")] == [2, 2, 3, 3, 2]


def test_missing_values_become_null(db):
    assert db.execute("SELECT text, food_stars FROM reviews WHERE review_id = 2").fetchone() == (None, None)


def test_an_opinion_with_two_topics_is_counted_under_both(db):
    rows = db.execute("SELECT topic FROM opinion_topics JOIN opinions USING (opinion_id) WHERE n = 2 ORDER BY topic").fetchall()
    assert rows == [("Overall",), ("Service",)]


def test_vectors_come_back_unchanged(db):
    ids, matrix = load_vectors(db)
    assert ids == [1, 2]
    assert np.array_equal(matrix, VECTORS)


def test_a_topic_not_in_the_topic_list_is_refused(tmp_path):
    bad = OPINIONS.assign(aspects=[["Food"], ["Parking"]])
    with pytest.raises(sqlite3.IntegrityError):
        build_database(tmp_path / "bad.db", REVIEWS, bad, TOPICS, VECTORS, {})


def test_an_unknown_sentiment_is_refused(tmp_path):
    bad = OPINIONS.assign(sentiment=["negative", "mixed"])
    with pytest.raises(sqlite3.IntegrityError):
        build_database(tmp_path / "bad.db", REVIEWS, bad, TOPICS, VECTORS, {})


def test_each_review_keeps_its_restaurant(db):
    assert db.execute("SELECT restaurant FROM reviews WHERE review_id = 1").fetchone() == ("Place A",)
    assert restaurants(db) == ["Place A"]


def test_two_restaurants_are_both_listed(tmp_path):
    path = tmp_path / "two.db"
    build_database(path, REVIEWS.assign(restaurant=["Place B", "Place A"]), OPINIONS, TOPICS, VECTORS, {})
    con = connect(path)
    assert restaurants(con) == ["Place A", "Place B"]
    con.close()


@pytest.mark.parametrize("bad", [REVIEWS.drop(columns="restaurant"), REVIEWS.assign(restaurant=["Place A", None]),
                                 REVIEWS.assign(restaurant=["Place A", "  "])])
def test_a_review_without_its_restaurant_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="restaurant"):
        build_database(tmp_path / "bad.db", bad, OPINIONS, TOPICS, VECTORS, {})
