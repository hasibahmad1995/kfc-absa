"""Tests for search filters (RAG step 5). Reviews and opinions here are made up.

Review 1: 2 stars, 2026-01-05.  Opinion 1 "waited a long time" (Service), opinion 2 "burger was cold" (Food).
Review 2: 5 stars, 2026-02-07.  Opinion 3 "order came late" (Delivery & takeout, Service).
All three opinions are negative.
"""
import numpy as np
import pandas as pd
import pytest

from kfc_absa import search_filters
from kfc_absa.database import build_database, connect
from kfc_absa.rag_search import filtered_ids, hybrid_search, keyword_search, search, vector_search

REVIEWS = pd.DataFrame([
    {"id": 1, "restaurant": "Place A", "rating": 2.0, "iso_date": "2026-01-05T10:00:00Z", "text": "x", "food": None, "service": None, "atmosphere": None},
    {"id": 2, "restaurant": "Place A", "rating": 5.0, "iso_date": "2026-02-07T12:00:00Z", "text": "y", "food": None, "service": None, "atmosphere": None},
])
OPINIONS = pd.DataFrame([
    {"id": 1, "n": 1, "opinion": "The customer waited a long time for the food.", "evidence": ["we waited ages"], "sentiment": "negative", "aspects": ["Service"]},
    {"id": 1, "n": 2, "opinion": "The burger was cold.", "evidence": ["burger cold"], "sentiment": "negative", "aspects": ["Food"]},
    {"id": 2, "n": 1, "opinion": "The order came late.", "evidence": ["came via Wolt, late"], "sentiment": "negative", "aspects": ["Delivery & takeout", "Service"]},
])
TOPICS = {"Food": "f", "Service": "s", "Delivery & takeout": "d"}
# Opinion vectors: opinion 1 = [1, 0, 0], opinion 2 = [0, 1, 0], opinion 3 = [0, 0, 1]. The question is closest to 3, then 2, then 1.
FAKE_EMBED = lambda texts: np.array([[0.0, 0.6, 0.8] for _ in texts])


@pytest.fixture
def con(tmp_path):
    path = tmp_path / "t.db"
    build_database(path, REVIEWS, OPINIONS, TOPICS, np.eye(3, dtype=np.float32), {"embedding_model": "made-up-model"})
    c = connect(path)
    yield c
    c.close()


# Which opinions pass: worked out by hand from the table in the docstring.
CASES = [
    (None, [1, 2, 3]),
    ({"stars": (None, 2)}, [1, 2]),                          # review 1 has 2 stars, review 2 has 5
    ({"stars": (3, None)}, [3]),
    ({"topics": ["Service"]}, [1, 3]),                       # opinion 3 has Service as its second topic
    ({"topics": ["Food", "Delivery & takeout"]}, [2, 3]),    # any of the topics
    ({"sentiment": ["positive"]}, []),
    ({"date": ("2026-02-01", None)}, [3]),
    ({"date": (None, "2026-01-05")}, [1, 2]),                # the end day is included, whatever the time on it
    ({"review_ids": [2]}, [3]),
    ({"topics": ["Service"], "stars": (None, 2)}, [1]),      # both must pass
]


@pytest.mark.parametrize("filters, expected", CASES)
def test_filtered_ids(con, filters, expected):
    assert filtered_ids(con, filters) == expected


def test_unknown_key_is_refused():
    with pytest.raises(ValueError, match="Unknown filter keys"):
        search_filters.check({"stars_min": 1})


def test_unknown_sentiment_is_refused():
    with pytest.raises(ValueError, match="Unknown sentiment"):
        search_filters.check({"sentiment": ["angry"]})


def test_from_after_to_is_refused():
    with pytest.raises(ValueError, match="after"):
        search_filters.check({"stars": (4, 2)})


def test_an_open_range_on_both_sides_is_no_filter():
    assert search_filters.check({"stars": (None, None), "topics": None}) == {}
    assert search_filters.to_elastic({"stars": (None, None)}) == []


def test_elastic_clauses():
    clauses = search_filters.to_elastic({"topics": ["Service"], "stars": (1, 2), "date": ("2025-01-01", "2025-12-31")})
    assert clauses == [{"terms": {"topics": ["Service"]}},
                       {"range": {"stars": {"gte": 1, "lte": 2}}},
                       {"range": {"date": {"gte": "2025-01-01", "lte": "2025-12-31||/d"}}}]


def test_keyword_search_keeps_only_filtered(con):
    assert sorted(keyword_search(con, "late waited")["opinion_id"]) == [1, 3]
    assert keyword_search(con, "late waited", filters={"stars": (None, 2)})["opinion_id"].tolist() == [1]


def test_vector_search_still_returns_k_after_the_filter(con):
    # Without a filter the best is opinion 3. With stars <= 2 it is gone, and the next two still come back.
    found = vector_search(con, "q", FAKE_EMBED, k=2, filters={"stars": (None, 2)})
    assert found["opinion_id"].tolist() == [2, 1]
    assert found["score"].tolist() == pytest.approx([0.6, 0.0])


def test_hybrid_uses_the_filter_in_both_searches(con):
    found = hybrid_search(con, "order late", FAKE_EMBED, filters={"topics": ["Food"]})
    assert found["opinion_id"].tolist() == [2]


def test_a_filter_that_leaves_nothing_gives_an_empty_result(con):
    never_called = lambda question, texts: pytest.fail("the reranker should not run on nothing")
    assert search(con, "q", FAKE_EMBED, never_called, filters={"sentiment": ["positive"]}).empty
    assert search(con, "q", FAKE_EMBED, never_called, filters={"sentiment": ["positive"]}, diverse=True).empty


@pytest.mark.parametrize("filters, words", [
    (None, ""),
    ({"stars": (4, None)}, "reviews with 4 stars or more"),
    ({"stars": (None, 2)}, "reviews with 2 stars or fewer"),
    ({"stars": (1, 2)}, "reviews with 1 to 2 stars"),
    ({"stars": (1, 1)}, "reviews with 1 star"),
    ({"stars": (5, 5)}, "reviews with 5 stars"),
    ({"date": ("2025-01-01", "2025-12-31")}, "reviews from 2025-01-01 to 2025-12-31"),
    ({"date": ("2025-01-01", None)}, "reviews from 2025-01-01 on"),
    ({"date": (None, "2025-12-31")}, "reviews up to 2025-12-31"),
    ({"review_ids": [3, 17]}, "2 reviews chosen before the search"),
    ({"topics": ["Service", "Food"], "sentiment": ["negative"], "stars": (4, None)},
     "opinions on Service or Food; negative opinions; reviews with 4 stars or more"),
])
def test_describe_says_the_filter_in_plain_words(filters, words):
    assert search_filters.describe(filters) == words
