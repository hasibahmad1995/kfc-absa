"""Tests for RAG search. Reviews and opinions here are made up."""
import numpy as np
import pandas as pd
import pytest

from kfc_absa.database import build_database, connect
from kfc_absa.rag_search import (embedding_model, hybrid_search, keyword_query, keyword_search, rerank, rrf_merge, search,
                                  vector_search)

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


def test_rrf_adds_one_over_60_plus_rank():
    merged = rrf_merge([["a", "b", "c"], ["c", "a"]])
    assert list(merged) == ["a", "c", "b"]                           # a: 1st and 2nd, c: 3rd and 1st, b: 2nd only
    assert merged["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert merged["b"] == pytest.approx(1 / 62)


def test_found_by_both_methods_beats_found_by_one():
    assert list(rrf_merge([["x", "both"], ["y", "both"]]))[0] == "both"


def test_hybrid_keeps_results_found_by_only_one_method(con):
    found = hybrid_search(con, "burger", FAKE_EMBED)                  # keyword finds only opinion 2; vectors rank 3, 2, 1
    assert found["opinion_id"].tolist()[0] == 2                       # found by both
    assert set(found["opinion_id"]) == {1, 2, 3}
    row = found.set_index("opinion_id").loc[3]
    assert pd.isna(row["keyword_rank"]) and row["vector_rank"] == 1


FAKE_RERANKER = lambda question, texts: [1.0 if "late" in t else 0.5 if "cold" in t else 0.0 for t in texts]


def test_reranker_order_wins():
    found = pd.DataFrame({"opinion_id": [7, 8, 9], "opinion": ["The fries were fresh.", "The order came late.", "The burger was cold."]})
    out = rerank("q", found, FAKE_RERANKER, k=2)
    assert out["opinion_id"].tolist() == [8, 9]
    assert out["hybrid_rank"].tolist() == [2, 3]


def test_search_reranks_the_hybrid_results(con):
    assert search(con, "burger", FAKE_EMBED, FAKE_RERANKER, k=3)["opinion_id"].tolist() == [3, 2, 1]
