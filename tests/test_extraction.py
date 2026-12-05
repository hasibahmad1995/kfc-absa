"""Tests for opinion extraction (no API calls). The reviews and answers here are made up."""
import json

import pytest

from kfc_absa.extraction import example_turns, load_examples, messages, to_tables, uncovered_parts

EXAMPLE = {"id": "e1", "stars": 2, "text": "Fries were cold. Staff was nice.",
           "opinions": [{"why": "w", "evidence": ["Fries were cold"], "opinion": "The fries were cold.", "sentiment": "negative",
                         "aspects": ["Food"], "sub_aspect": "fries"}],
           "wishes": [], "skipped": [{"quote": "Staff was nice", "why": "test"}]}


def test_examples_with_a_quote_not_in_the_text_are_refused(tmp_path):
    bad = dict(EXAMPLE, skipped=[{"quote": "not in the review", "why": "x"}])
    path = tmp_path / "fewshot.json"
    path.write_text(json.dumps({"master_aspects": {"Food": "f"}, "examples": [bad]}))
    with pytest.raises(ValueError):
        load_examples(path)


def test_examples_become_chat_turns_before_the_review():
    msgs = messages("SYSTEM", example_turns([EXAMPLE]), 4, "Great wings.")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "Stars: 2\n\nReview: Fries were cold. Staff was nice."
    assert json.loads(msgs[2]["content"])["opinions"][0]["opinion"] == "The fries were cold."
    assert msgs[3]["content"] == "Stars: 4\n\nReview: Great wings."


def test_answers_become_tables_numbered_inside_each_review():
    answers = {"7": {"answer": {"opinions": [{"opinion": "a"}, {"opinion": "b"}], "wishes": [{"wish": "w"}],
                                "skipped": [{"quote": "q", "why": "y"}]}}}
    ops, wishes, skips = to_tables(answers, [7, 8])          # review 8 has no answer
    assert ops[["id", "n", "opinion"]].values.tolist() == [[7, 1, "a"], [7, 2, "b"]]
    assert len(wishes) == 1 and len(skips) == 1


def test_uncovered_parts_finds_text_no_quote_covers():
    text = "Fries were cold. The burger was missing from the bag. Ok."
    assert uncovered_parts(text, ["Fries were cold"]) == ["The burger was missing from the bag. Ok"]
    assert uncovered_parts(text, ["Fries were cold", "The burger was missing from the bag"]) == []   # "Ok" alone is too short
