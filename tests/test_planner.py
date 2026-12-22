"""Tests for the planner's self-query step. No model is called: the replies are written by hand."""
import json
import sqlite3

import numpy as np
import pytest

from kfc_absa import planner
from kfc_absa.planner import check_plan, filter_options, in_question, options_for, planner_system, reply_schema, widen


@pytest.fixture
def con():
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE reviews (review_id INTEGER, stars REAL, date TEXT);
        CREATE TABLE opinions (opinion_id INTEGER, review_id INTEGER, sentiment TEXT);
        CREATE TABLE topics (topic TEXT, description TEXT);
        CREATE TABLE opinion_topics (opinion_id INTEGER, topic TEXT);
        INSERT INTO reviews VALUES (1, 1.0, '2022-03-01T10:00:00Z'), (2, 5.0, '2025-07-09T12:00:00Z');
        INSERT INTO opinions VALUES (1, 1, 'negative'), (2, 2, 'positive');
        INSERT INTO topics VALUES ('Food', 'How the food tastes.'), ('Service', 'How staff serve.'), ('Unused', 'No opinion has it.');
        INSERT INTO opinion_topics VALUES (1, 'Food'), (2, 'Service');
    """)
    return con


@pytest.fixture
def options(con):
    return filter_options(con)


def test_options_come_from_the_database(options):
    assert options == {"topics": {"Food": "How the food tastes.", "Service": "How staff serve."},
                       "sentiment": ["negative", "positive"], "stars": (1, 5), "date": ("2022-03-01", "2025-07-09")}


def test_the_prompt_lists_what_the_database_holds(options):
    text = planner_system(options, "2026-12-19")
    assert "- Food: How the food tastes." in text and "Unused" not in text
    assert "Feelings: negative, positive" in text and "from 1 to 5" in text and "from 2022-03-01 to 2025-07-09" in text
    assert text.endswith("Today: 2026-12-19")


def test_the_schema_allows_only_database_values(options):
    schema = reply_schema(options)["schema"]
    assert set(schema["required"]) == set(planner.FILTERS) and schema["additionalProperties"] is False
    topic = schema["properties"]["topics"]["anyOf"][0]["properties"]["values"]["items"]
    assert topic["enum"] == ["Food", "Service"]
    json.dumps(schema)                      # plain JSON, so it can be sent


def test_a_long_topic_list_must_be_shortlisted_first(options, monkeypatch):
    monkeypatch.setattr(planner, "MAX_LISTED", 1)
    for build in (lambda: planner_system(options, "2026-12-19"), lambda: reply_schema(options), lambda: options_for("q", options)):
        with pytest.raises(ValueError, match="too many"):
            build()


def test_words_are_found_whatever_their_case_spaces_or_quote_marks():
    assert in_question("Complained  about", "Who COMPLAINED about the fries?") is True
    assert in_question("complaints", "What did people complain about?") is False
    assert in_question("Don’t like", "What do people don't like here?") is True
    assert in_question("in 2025.", "What changed in 2025?") is True
    assert in_question("", "anything") is False and in_question("  ?", "anything?") is False


def test_a_good_reply_becomes_a_filter(options):
    reply = {"topics": {"values": ["food"], "words": "the food"},
             "sentiment": {"values": ["negative"], "words": "complain"},
             "stars": {"from": 1, "to": 2, "words": "1- or 2-star"},
             "date": {"from": "2025-01-01", "to": "2025-12-31", "words": "in 2025"}}
    question = "What did 1- or 2-star reviewers complain about the food in 2025?"
    filters, words, problems = check_plan(reply, question, options)
    assert filters == {"topics": ["Food"], "sentiment": ["negative"], "stars": (1, 2), "date": ("2025-01-01", "2025-12-31")}
    assert words["date"] == "in 2025" and problems == []


def test_a_filter_the_question_does_not_ask_for_is_dropped(options):
    reply = {"topics": None, "sentiment": {"values": ["negative"], "words": "bad experiences"}, "stars": None, "date": None}
    filters, words, problems = check_plan(reply, "What do people say about the fries?", options)
    assert filters == {} and words == {} and "not in the question" in problems[0]


def test_values_the_database_does_not_have_are_left_out(options):
    reply = {"topics": {"values": ["Food", "Parking"], "words": "food"}, "sentiment": {"values": ["angry"], "words": "food"},
             "stars": {"from": 0, "to": 3, "words": "food"}, "date": None}
    filters, _, problems = check_plan(reply, "Is the food good?", options)
    assert filters == {"topics": ["Food"]}
    assert any("Parking" in p for p in problems) and any("sentiment" in p for p in problems) and any("outside" in p for p in problems)


@pytest.mark.parametrize("entry", [
    {"from": "2025-12-31", "to": "2025-01-01", "words": "x"},       # from after to
    {"from": "2025-13-01", "to": None, "words": "x"},               # not a day
    {"from": 2025, "to": None, "words": "x"},                       # not text
    {"from": None, "to": None, "words": "x"},                       # nothing set
    "2025",                                                          # not an object
])
def test_bad_dates_are_dropped(options, entry):
    filters, _, problems = check_plan({"date": entry}, "x", options)
    assert filters == {}


def test_stars_must_be_whole_numbers(options):
    for bad in (2.5, True, "2"):
        filters, _, problems = check_plan({"stars": {"from": bad, "to": None, "words": "x"}}, "x", options)
        assert filters == {} and "whole number" in problems[0]
    filters, _, _ = check_plan({"stars": {"from": 4.0, "to": None, "words": "x"}}, "x", options)
    assert filters == {"stars": (4, None)}


def test_dates_outside_the_reviews_are_kept(options):
    filters, _, problems = check_plan({"date": {"from": "2019-01-01", "to": "2019-12-31", "words": "2019"}}, "Any in 2019?", options)
    assert filters == {"date": ("2019-01-01", "2019-12-31")} and problems == []


def test_odd_replies_give_no_filter(options):
    assert check_plan(None, "x", options)[0] == {}
    filters, _, problems = check_plan({"price": {"values": ["cheap"], "words": "x"}, "topics": {"values": "Food", "words": "x"}},
                                      "x", options)
    assert filters == {} and any("unknown filter" in p for p in problems) and any("list of text" in p for p in problems)


WORDS = ("food", "staff", "clean", "price")


def fake_embed(texts):
    """One direction per word in WORDS: a text points along the words it holds."""
    out = np.asarray([[float(w in t.lower()) for w in WORDS] for t in texts]) + 1e-9
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_a_long_list_is_cut_to_the_voted_and_the_closest_topics(monkeypatch):
    topics = {"Food": "The food.", "Service": "How staff serve.", "Cleanliness": "How clean it is.", "Price": "The price.",
              "Other": "Anything else."}
    options = {"topics": topics, "sentiment": ["negative"], "stars": (1, 5), "date": ("2022-01-01", "2025-12-31")}
    monkeypatch.setattr(planner, "MAX_LISTED", 3)
    voted = lambda question: ["Other", "Food"]                  # e.g. the topics of the closest opinions
    short = options_for("Was the staff clean?", options, fake_embed, voted)
    assert len(short["topics"]) == planner.SHORTLIST or set(short["topics"]) == set(topics)
    monkeypatch.setattr(planner, "SHORTLIST", 3)
    short = planner.shortlist("Was the staff clean?", options, fake_embed, voted, k=3)
    assert list(short["topics"]) == ["Service", "Cleanliness", "Other"]     # 1 voted (k // 2), then the 2 closest; database order
    assert short["sentiment"] == options["sentiment"] and "Price" not in planner_system(short, "2026-12-19")


def test_nearest_topics_counts_the_topics_of_the_closest_opinions(con, monkeypatch):
    vectors = ([1, 2], np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    monkeypatch.setattr(planner, "vectors_of", lambda con_: vectors)
    topics = planner.nearest_topics(con, lambda texts: np.asarray([[0.1, 0.9]]), n=1)
    assert topics("anything") == ["Service"]


def test_a_topic_filter_that_leaves_too_few_opinions_is_dropped(con):
    filters, note = widen(con, {"topics": ["Food"]})
    assert filters == {} and "Food" in note and "1 opinions" in note


def test_date_stars_and_feeling_stay_when_the_topic_is_dropped(con):
    kept = {"sentiment": ["negative"], "stars": (1, 2), "date": ("2022-01-01", "2022-12-31")}
    filters, note = widen(con, {"topics": ["Food"], **kept})
    assert filters == kept and note is not None


def test_a_topic_filter_with_enough_opinions_stays(con):
    assert widen(con, {"topics": ["Food"]}, enough=1) == ({"topics": ["Food"]}, None)


def test_a_filter_without_a_topic_is_never_changed(con):
    assert widen(con, {"sentiment": ["positive"]}) == ({"sentiment": ["positive"]}, None)
    assert widen(con, {}) == ({}, None)


def test_v2_adds_only_the_feeling_rule(options):
    v1, v2 = planner_system(options, "2026-12-19"), planner_system(options, "2026-12-19", planner.PLANNER_RULES_V2)
    assert planner.PLANNER_RULES == planner.PLANNER_RULES_V1                 # v2 was tested and not taken (notebook 10, section 9)
    assert "leave the feeling filter null" in v2 and "leave the feeling filter null" not in v1
    assert v2.split("\n\nTopics")[1] == v1.split("\n\nTopics")[1]          # the values from the database are the same


def test_the_planner_thinks_at_low():
    assert planner.PLANNER_REASONING == {"effort": "low"}                 # chosen in notebook 10, section 10


def test_the_cache_settings_change_with_the_prompt(options):
    schema = reply_schema(options)
    a = planner.planner_settings(planner_system(options, "2026-12-19"), schema)
    assert a == planner.planner_settings(planner_system(options, "2026-12-19"), schema)
    assert a != planner.planner_settings(planner_system(options, "2026-12-20"), schema)
