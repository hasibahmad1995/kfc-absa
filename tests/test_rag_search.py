"""Tests for RAG search. Reviews and opinions here are made up."""
import numpy as np
import pandas as pd
import pytest

from kfc_absa.database import build_database, connect
from kfc_absa.rag_search import (embedding_model, hybrid_search, keyword_query, keyword_search, mmr, rerank, rrf_merge, search,
                                  sqlite_vectors, stretch, vector_search)

REVIEWS = pd.DataFrame([{"id": 1, "restaurant": "Place A", "rating": 2.0, "iso_date": "2026-01-05T10:00:00Z", "text": "x", "food": None, "service": None, "atmosphere": None}])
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



def test_hybrid_search_can_use_another_models_vectors(con):
    other = ([1, 2, 3], np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32))
    found = hybrid_search(con, "no such word", lambda texts: np.array([[1.0, 0.0] for _ in texts]), store=other)
    assert found["opinion_id"].tolist() == [1, 3, 2] and found["vector_rank"].tolist() == [1, 2, 3]

FAKE_RERANKER = lambda question, texts: [1.0 if "late" in t else 0.5 if "cold" in t else 0.0 for t in texts]


def test_reranker_order_wins():
    found = pd.DataFrame({"opinion_id": [7, 8, 9], "opinion": ["The fries were fresh.", "The order came late.", "The burger was cold."]})
    out = rerank("q", found, FAKE_RERANKER, k=2)
    assert out["opinion_id"].tolist() == [8, 9]
    assert out["hybrid_rank"].tolist() == [2, 3]


def test_search_reranks_the_hybrid_results(con):
    assert search(con, "burger", FAKE_EMBED, FAKE_RERANKER, k=3)["opinion_id"].tolist() == [3, 2, 1]


# Step 4b: MMR ---------------------------------------------------------------------------------------------------------

# The hand example from notebook 08: B repeats A (similarity 0.95), C is different (similarity 0.6 to A).
HAND = pd.DataFrame({"opinion_id": [1, 2, 3], "opinion": ["A: fries were cold", "B: the fries were cold too", "C: burger was cold"],
                     "score": [0.90, 0.88, 0.80]})
HAND_VECTORS = np.array([[1.0, 0.0, 0.0], [0.95, np.sqrt(1 - 0.95 ** 2), 0.0], [0.6, 0.0, 0.8]])


def test_mmr_picks_the_different_opinion_before_the_repeat():
    out = mmr(HAND, HAND_VECTORS, k=3, lam=0.5, stretched=False)      # the hand example uses the scores as they are
    assert out["opinion_id"].tolist() == [1, 3, 2]          # second pick: C = 0.40 - 0.30 = 0.10 beats B = 0.44 - 0.475
    assert out["rerank_rank"].tolist() == [1, 3, 2]
    assert out["similar_to_picked"].tolist()[1:] == pytest.approx([0.6, 0.95])
    assert pd.isna(out["similar_to_picked"][0])


def test_stretch_makes_the_best_1_and_the_worst_0():
    assert stretch([0.12, 0.10, 0.00]).tolist() == pytest.approx([1.0, 0.10 / 0.12, 0.0])   # 0.10 becomes 0.83
    assert stretch([0.4, 0.4]).tolist() == [1.0, 1.0]                                      # all equal: no spread


def test_mmr_uses_stretched_scores_but_returns_the_reranker_scores():
    # Stretched, the hand example's scores become 1, 0.8 and 0: B's relevance now outweighs its repeat of A.
    out = mmr(HAND, HAND_VECTORS, k=3, lam=0.5)
    assert out["opinion_id"].tolist() == [1, 2, 3]
    assert out["score"].tolist() == [0.90, 0.88, 0.80]


def test_lambda_one_keeps_the_reranker_order():
    assert mmr(HAND, HAND_VECTORS, k=3, lam=1.0)["opinion_id"].tolist() == [1, 2, 3]


def test_mmr_returns_at_most_k():
    assert len(mmr(HAND, HAND_VECTORS, k=2)) == 2


def test_mmr_refuses_scores_outside_0_to_1():
    with pytest.raises(ValueError):
        mmr(HAND.assign(score=[2.5, 1.0, -3.0]), HAND_VECTORS)


def test_sqlite_vectors_come_back_in_the_asked_order(con):
    assert sqlite_vectors(con)([3, 1]).tolist() == np.eye(3, dtype=np.float32)[[2, 0]].tolist()


def test_search_with_mmr_runs_on_sqlite(con):
    # The stored vectors are all at right angles (similarity 0), so MMR keeps the reranker's order.
    assert search(con, "burger", FAKE_EMBED, FAKE_RERANKER, k=3, diverse=True)["opinion_id"].tolist() == [3, 2, 1]


def test_a_question_vector_from_the_wrong_model_is_refused(con):
    from kfc_absa.rag_search import vector_search
    other = ([1, 2, 3], np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32))
    with pytest.raises(ValueError, match="embed must be the model"):
        vector_search(con, "cold", lambda texts: np.ones((len(texts), 3), dtype=np.float32), store=other)


def test_a_store_without_an_opinion_gives_a_clear_error(con):
    from kfc_absa.rag_search import sqlite_vectors, vector_search
    with pytest.raises(ValueError, match="no stored vector for opinions \\[3\\]"):
        sqlite_vectors(con, ([1, 2], np.eye(2, dtype=np.float32)))
    with pytest.raises(ValueError, match="no stored vector for opinions \\[3\\]"):
        vector_search(con, "cold", lambda t: np.ones((1, 2), dtype=np.float32), store=([1, 2], np.eye(2, dtype=np.float32)))
    with pytest.raises(ValueError, match="3 ids but 2 vectors"):
        sqlite_vectors(con, ([1, 2, 3], np.eye(2, dtype=np.float32)))
