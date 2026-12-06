"""Tests for RAG search. Reviews and opinions here are made up."""
import numpy as np
import pandas as pd
import pytest

from kfc_absa.database import build_database, connect
from kfc_absa.rag_search import embedding_model, keyword_query, keyword_search, vector_search

REVIEWS = pd.DataFrame([{"id": 1, "rating": 2.0, "iso_date": "2026-01-05T10:00:00Z", "text": "x", "food": None, "service": None, "atmosphere": None}])
OPINIONS = pd.DataFrame([
    {"id": 1, "n": 1, "opinion": "The customer waited a long time for the food.", "evidence": ["we waited ages"], "sentiment": "negative", "aspects": ["Service"]},
    {"id": 1, "n": 2, "opinion": "The burger was cold.", "evidence": ["burger cold"], "sentiment": "negative", "aspects": ["Food"]},
    {"id": 1, "n": 3, "opinion": "The order came late.", "evidence": ["came via Wolt, late"], "sentiment": "negative", "aspects": ["Delivery & takeout"]},
])
TOPICS = {"Food": "f", "Service": "s", "Delivery & takeout": "d"}


@pytest.fixture
def con(tmp_path):
    path = tmp_path / "t.db"
    build_database(path, REVIEWS, OPINIONS, TOPICS, np.eye(3, dtype=np.float32), {"embedding_model": "made-up-model"})
    c = connect(path)
    yield c
    c.close()


def test_word_forms_match_by_stem(con):
    assert keyword_search(con, "waiting")["opinion_id"].tolist() == [1]      # waiting ~ waited


def test_quotes_are_searched_too(con):
    assert keyword_search(con, "wolt")["opinion_id"].tolist() == [3]         # only in the quote


def test_best_match_comes_first(con):
    assert keyword_search(con, "cold burger food")["opinion_id"].tolist()[0] == 2


def test_no_matching_word_gives_no_rows(con):
    assert keyword_search(con, "music").empty


def test_fts_syntax_in_a_question_is_harmless(con):
    assert keyword_query('burger" OR NOT* (cold') == '"burger" OR "or" OR "not" OR "cold"'
    keyword_search(con, 'burger" OR NOT* (cold')


# Opinion vectors in the fixture: opinion 1 = [1, 0, 0], opinion 2 = [0, 1, 0], opinion 3 = [0, 0, 1].
FAKE_EMBED = lambda texts: np.array([[0.0, 0.6, 0.8] for _ in texts])


def test_closest_meaning_comes_first(con):
    found = vector_search(con, "any question", FAKE_EMBED)
    assert found["opinion_id"].tolist() == [3, 2, 1]
    assert found["score"].tolist() == pytest.approx([0.8, 0.6, 0.0])
    assert found["opinion"].iloc[0] == "The order came late."


def test_vector_search_returns_at_most_k(con):
    assert len(vector_search(con, "any question", FAKE_EMBED, k=2)) == 2


def test_the_database_names_its_embedding_model(con):
    assert embedding_model(con) == "made-up-model"
