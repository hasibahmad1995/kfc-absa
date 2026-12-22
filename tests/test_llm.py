"""Tests for model calls. A fake client stands in for OpenRouter, so no API call is made."""
from types import SimpleNamespace

import pytest

from kfc_absa.llm import OfflineError, SavedAnswers, ask_all, chat_json, parse_json


def reply(content, finish="stop"):
    usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 5,
                                                "prompt_tokens_details": {"cached_tokens": 4}, "completion_tokens_details": None})
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)], usage=usage)


@pytest.fixture(autouse=True)
def online(monkeypatch):
    """These tests use a fake client, so they run the same whether or not offline mode is set outside."""
    monkeypatch.delenv("KFC_ABSA_OFFLINE", raising=False)


class FakeClient:
    def __init__(self, contents):
        self.contents, self.calls = iter(contents), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return reply(next(self.contents))


def test_json_inside_a_code_block_is_read():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_an_empty_answer_is_tried_again():
    client = FakeClient(["", '{"ok": true}'])
    answer, use, problems = chat_json(client, "m", [], provider="p", reasoning={"enabled": True}, max_tokens=99)
    assert answer == {"ok": True} and len(client.calls) == 2 and "empty answer" in problems[0]
    assert use == {"prompt_tokens": 10, "cached_tokens": 4, "completion_tokens": 5, "reasoning_tokens": 0}
    sent = client.calls[0]
    assert sent["extra_body"]["provider"] == {"order": ["p"], "allow_fallbacks": False, "require_parameters": True}
    assert sent["max_tokens"] == 99 and sent["temperature"] == 0


def test_a_schema_asks_for_that_shape_and_none_for_any_json():
    client = FakeClient(['{"a": 1}', '{"a": 1}'])
    schema = {"name": "s", "strict": True, "schema": {"type": "object"}}
    chat_json(client, "m", [], schema=schema)
    chat_json(client, "m", [])
    assert client.calls[0]["response_format"] == {"type": "json_schema", "json_schema": schema}
    assert client.calls[1]["response_format"] == {"type": "json_object"}


def test_no_answer_after_all_tries_gives_none():
    answer, use, problems = chat_json(FakeClient(["not json", "still not"]), "m", [])
    assert answer is None and len(problems) == 2


def test_offline_mode_never_calls_the_model(monkeypatch):
    monkeypatch.setenv("KFC_ABSA_OFFLINE", "1")
    client = FakeClient(['{"a": 1}'])
    with pytest.raises(OfflineError):
        chat_json(client, "m", [])
    assert client.calls == []


def test_ask_all_skips_saved_keys_and_keeps_failures_out():
    store, asked = {"a": 1}, []

    def ask(k):
        asked.append(k)
        return (None, ["broke"]) if k == "c" else (k.upper(), [])

    logged = []
    assert ask_all(store, ["a", "b", "c"], ask, log=logged.append) == 2
    assert sorted(asked) == ["b", "c"] and store == {"a": 1, "b": "B"} and logged == ["c: broke"]


def test_saved_answers_survive_a_restart(tmp_path):
    path = tmp_path / "answers.json"
    first = SavedAnswers(path)
    first.fill(["x"], lambda k: ({"v": 1}, []))
    assert SavedAnswers(path) == {"x": {"v": 1}}


def test_cost_meter_waits_until_the_usage_stops_moving(monkeypatch):
    from kfc_absa import llm
    readings = iter([1.0, 1.0, 1.1, 1.25, 1.25])     # before; not updated yet; updated in two parts; then the same
    monkeypatch.setattr(llm, "offline", lambda: False)
    monkeypatch.setattr(llm, "credits_used", lambda: next(readings))
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    with llm.CostMeter() as meter:
        pass
    assert meter.cost == 0.25


def test_cost_meter_gives_up_after_six_checks(monkeypatch):
    from kfc_absa import llm
    monkeypatch.setattr(llm, "offline", lambda: False)
    monkeypatch.setattr(llm, "credits_used", lambda: 1.0)
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    with llm.CostMeter() as meter:
        pass
    assert meter.cost == 0 and len(waits) == 6


def test_a_seed_is_sent_only_when_given():
    client = FakeClient(['{"a": 1}', '{"a": 1}'])
    chat_json(client, "m", [], seed=7)
    chat_json(client, "m", [])
    assert client.calls[0]["seed"] == 7 and "seed" not in client.calls[1]
