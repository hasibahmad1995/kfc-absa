"""Tests for RAG search. Reviews and opinions here are made up."""
import numpy as np
import pandas as pd
import pytest

from kfc_absa.database import build_database, connect
from kfc_absa.rag_search import keyword_query, keyword_search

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
    build_database(path, REVIEWS, OPINIONS, TOPICS, np.eye(3, dtype=np.float32), {})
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
