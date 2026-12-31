"""Tests for the Elasticsearch search copy. Reviews and opinions here are made up.

The first tests need no server: they check the documents and the requests with a fake client.
The last tests use the real Elasticsearch from docker-compose.yml, on a throw-away index, and are skipped when it is not running.
On GitHub (CI=true) they fail instead of being skipped, because the workflow starts Elasticsearch.
"""
import os
import uuid

import numpy as np
import pandas as pd
import pytest

from kfc_absa import elastic
from kfc_absa.database import build_database, connect
from kfc_absa.rag_search import filtered_ids, hybrid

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
# Opinion vectors: opinion 1 = [1, 0, 0], opinion 2 = [0, 1, 0], opinion 3 = [0, 0, 1].
FAKE_EMBED = lambda texts: np.array([[0.0, 0.6, 0.8] for _ in texts])


@pytest.fixture
def con(tmp_path):
    path = tmp_path / "t.db"
    build_database(path, REVIEWS, OPINIONS, TOPICS, np.eye(3, dtype=np.float32), {"embedding_model": "made-up-model"})
    c = connect(path)
    yield c
    c.close()


def test_one_document_per_opinion_with_review_fields(con):
    docs = dict(elastic.documents(con))
    assert list(docs) == [1, 2, 3]
    assert docs[3]["topics"] == ["Delivery & takeout", "Service"]
    assert docs[3]["quotes"] == ["came via Wolt, late"]
    assert docs[3]["stars"] == 5.0 and docs[3]["date"] == "2026-02-07T12:00:00Z" and docs[3]["review_id"] == 2
    assert docs[2]["vector"] == [0.0, 1.0, 0.0]


def test_documents_can_take_vectors_from_another_model(con):
    other = ([1, 2, 3], np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32))
    docs = dict(elastic.documents(con, store=other))
    assert docs[3]["vector"] == pytest.approx([0.6, 0.8])


def test_build_index_needs_both_store_and_model(con):
    with pytest.raises(ValueError, match="both"):
        elastic.build_index(None, con, index="unused", store=([1, 2, 3], np.eye(3, dtype=np.float32)))


def test_mapping_keeps_the_embedding_model_and_vector_size():
    m = elastic.mapping(384, "some-model")
    assert m["_meta"]["embedding_model"] == "some-model"
    assert m["properties"]["vector"]["dims"] == 384
    assert m["properties"]["opinion"]["type"] == "text" and m["properties"]["sentiment"]["type"] == "keyword"


class FakeES:
    """Keeps the last search request and answers with fixed hits."""

    def __init__(self, hits):
        self.hits, self.request = hits, None

    def search(self, **request):
        self.request = request
        return {"hits": {"hits": [{"_id": str(i), "_score": s, "_source": {"opinion": t}} for i, s, t in self.hits]}}


def test_keyword_request_searches_sentence_and_quotes():
    es = FakeES([(7, 3.5, "The fries were cold.")])
    found = elastic.keyword_search(es, "cold fries", k=5)
    assert es.request["query"]["multi_match"]["fields"] == ["opinion", "quotes"] and es.request["size"] == 5
    assert found.to_dict("records") == [{"opinion_id": 7, "opinion": "The fries were cold.", "score": 3.5}]


def test_vector_score_is_turned_back_into_cosine():
    es = FakeES([(7, 0.9, "a"), (8, 0.5, "b")])            # Elasticsearch gives (1 + cosine) / 2
    found = elastic.vector_search(es, "q", FAKE_EMBED, k=2)
    assert found["score"].tolist() == pytest.approx([0.8, 0.0])
    assert es.request["knn"]["query_vector"] == pytest.approx([0.0, 0.6, 0.8]) and es.request["knn"]["k"] == 2


# With the real Elasticsearch ----------------------------------------------------------------------------------------

def _server():
    try:
        return elastic.connect()
    except Exception:
        return None


@pytest.fixture(scope="module")
def es_con(tmp_path_factory):
    """The same small database as con, built once for the file: the tests on the index only read it."""
    path = tmp_path_factory.mktemp("es") / "t.db"
    build_database(path, REVIEWS, OPINIONS, TOPICS, np.eye(3, dtype=np.float32), {"embedding_model": "made-up-model"})
    c = connect(path)
    yield c
    c.close()


@pytest.fixture(scope="module")
def es_index(es_con):
    """One test index for the whole file (building it takes about 2 s); every test that uses it only searches."""
    es = _server()
    if es is None:
        if os.environ.get("CI") == "true":
            pytest.fail("Elasticsearch should be running in CI (see .github/workflows/tests.yml)")
        pytest.skip("Elasticsearch is not running (docker compose up -d)")
    name = f"test-opinions-{uuid.uuid4().hex[:8]}"
    count = elastic.build_index(es, es_con, index=name)
    yield es, name, count
    es.indices.delete(index=name, ignore_unavailable=True)


@pytest.mark.slow
def test_every_opinion_is_loaded(es_index):
    es, name, count = es_index
    assert count == 3 and elastic.embedding_model(es, name) == "made-up-model"


@pytest.mark.slow
def test_word_forms_match_by_stem(es_index):
    es, name, _ = es_index
    assert elastic.keyword_search(es, "waiting", index=name)["opinion_id"].tolist() == [1]      # waiting ~ waited


@pytest.mark.slow
def test_quotes_are_searched_too(es_index):
    es, name, _ = es_index
    assert elastic.keyword_search(es, "wolt", index=name)["opinion_id"].tolist() == [3]


@pytest.mark.slow
def test_closest_meaning_comes_first(es_index):
    es, name, _ = es_index
    found = elastic.vector_search(es, "any question", FAKE_EMBED, index=name)
    assert found["opinion_id"].tolist() == [3, 2, 1]
    assert found["score"].tolist() == pytest.approx([0.8, 0.6, 0.0], abs=1e-6)


@pytest.mark.slow
def test_hybrid_runs_on_elasticsearch(es_index):
    es, name, _ = es_index
    found = hybrid("burger", *elastic.searchers(es, FAKE_EMBED, index=name))
    assert found["opinion_id"].tolist()[0] == 2                         # found by both searches


@pytest.mark.slow
def test_a_separate_index_with_another_model(con):
    es = _server()
    if es is None:
        pytest.skip("Elasticsearch is not running (docker compose up -d)")
    name = f"test-opinions-{uuid.uuid4().hex[:8]}"
    other = ([1, 2, 3], np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32))
    try:
        assert elastic.build_index(es, con, index=name, store=other, model="other-model") == 3
        assert elastic.embedding_model(es, name) == "other-model"
        found = elastic.vector_search(es, "q", lambda texts: np.array([[0.0, 1.0] for _ in texts]), index=name)
        assert found["opinion_id"].tolist() == [2, 3, 1]
    finally:
        es.indices.delete(index=name, ignore_unavailable=True)


@pytest.mark.slow
def test_vectors_come_back_in_the_asked_order(es_index):
    es, name, _ = es_index
    got = elastic.vectors(es, index=name)([3, 1])
    assert got.tolist() == np.eye(3, dtype=np.float32)[[2, 0]].tolist()


# Filters (step 5): Elasticsearch must keep the same opinions as SQLite. The cases are worked out by hand in test_search_filters.py.
FILTERS = [{"stars": (None, 2)}, {"topics": ["Service"]}, {"date": (None, "2026-01-05")}, {"review_ids": [2]},
           {"topics": ["Service"], "stars": (None, 2)}, {"sentiment": ["positive"]}]


@pytest.mark.parametrize("filters", FILTERS)
@pytest.mark.slow
def test_filters_keep_the_same_opinions_as_sqlite(es_index, con, filters):
    es, name, _ = es_index
    expected = filtered_ids(con, filters)
    found = elastic.vector_search(es, "q", FAKE_EMBED, k=10, index=name, filters=filters)
    assert sorted(found["opinion_id"]) == expected                     # vector search returns every opinion that passes


@pytest.mark.slow
def test_keyword_filter_on_elasticsearch(es_index):
    es, name, _ = es_index
    assert sorted(elastic.keyword_search(es, "late waited", index=name)["opinion_id"]) == [1, 3]
    assert elastic.keyword_search(es, "late waited", index=name, filters={"stars": (None, 2)})["opinion_id"].tolist() == [1]


@pytest.mark.slow
def test_vector_filter_runs_inside_the_knn_search(es_index):
    # Best without a filter is opinion 3. Filtering after a top-1 search would leave nothing; inside the search it gives opinion 2.
    es, name, _ = es_index
    found = elastic.vector_search(es, "q", FAKE_EMBED, k=1, index=name, filters={"stars": (None, 2)})
    assert found["opinion_id"].tolist() == [2]


def test_a_store_missing_a_vector_fails_before_the_old_index_is_deleted(con):
    class Recorder:
        def __init__(self):
            self.calls = []
            self.indices = self

        def delete(self, **kw):
            self.calls.append("delete")

    es = Recorder()
    with pytest.raises(ValueError, match="no stored vector for opinions"):
        elastic.build_index(es, con, index="unused", store=([1, 2], np.eye(2, dtype=np.float32)), model="m")
    assert es.calls == []
