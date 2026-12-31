"""Tests for the reply cache. Most use a small stand-in for Redis; the last one uses the real Redis if it is running."""
import os
import uuid

import pytest

from kfc_absa import cache
from kfc_absa.cache import ReplyCache, normalise, settings_id


class FakeRedis(dict):
    def set(self, key, value, ex=None):
        self[key] = value
        self.expires = ex


def test_questions_differing_only_in_capitals_and_spaces_share_a_key():
    c = ReplyCache(FakeRedis(), "planner", "s1")
    assert c.key("Is there car parking?") == c.key("  is there   CAR parking? ") == "kfc-absa:planner:s1:is there car parking?"
    assert c.key("Is there parking?") != c.key("Is there car parking?")
    assert normalise("A\n b") == "a b"


def test_the_settings_id_changes_when_any_setting_changes():
    assert settings_id("model", {"effort": "low"}, "prompt") == settings_id("model", {"effort": "low"}, "prompt")
    assert len({settings_id("model", {"effort": "low"}, "prompt"), settings_id("model", {"effort": "max"}, "prompt"),
                settings_id("model", {"effort": "low"}, "prompt 2")}) == 3


def test_the_model_is_asked_once_then_the_saved_reply_is_used():
    asked = []

    def ask(question):
        asked.append(question)
        return {"topics": None}, []
    c = ReplyCache(FakeRedis(), "planner", "s1")
    assert c.ask("Is there car parking?", ask) == ({"topics": None}, [], False)
    assert c.ask("is there car parking?", ask) == ({"topics": None}, [], True)
    assert asked == ["Is there car parking?"]


def test_new_settings_do_not_reuse_old_replies():
    store = FakeRedis()
    ReplyCache(store, "planner", "old").put("q", {"a": 1})
    assert ReplyCache(store, "planner", "new").get("q") is None


def test_a_failed_reply_is_not_saved():
    c = ReplyCache(FakeRedis(), "planner", "s1")
    assert c.ask("q", lambda q: (None, ["empty answer"])) == (None, ["empty answer"], False)
    assert c.get("q") is None


def test_keys_expire():
    store = FakeRedis()
    ReplyCache(store, "planner", "s1", ttl_days=2).put("q", {"a": 1})
    assert store.expires == 2 * 24 * 3600


@pytest.mark.slow
def test_with_the_real_redis():
    try:
        client = cache.connect()
    except Exception:
        if os.environ.get("CI") == "true":
            pytest.fail("Redis should be running in CI")
        pytest.skip("Redis is not running (docker compose up -d)")
    c = ReplyCache(client, f"test-{uuid.uuid4().hex[:8]}", "s1")
    try:
        c.put("Is there car parking?", {"topics": {"values": ["Location"], "words": "car parking"}})
        assert c.get("is there car parking?") == {"topics": {"values": ["Location"], "words": "car parking"}}
        assert 0 < client.ttl(c.key("Is there car parking?")) <= cache.TTL_DAYS * 24 * 3600
    finally:
        client.delete(c.key("Is there car parking?"))
