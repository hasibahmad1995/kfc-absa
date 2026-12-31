"""Tests for text-to-SQL. No API calls: the model is replaced by a fake that returns fixed replies. Data here is made up."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from kfc_absa.text_to_sql import (ANSWER_SYSTEM, ANSWER_SYSTEM_V1, ANSWER_SYSTEM_V2, ANSWER_SYSTEM_V3, ANSWER_SYSTEM_V4, UnsafeSQL, answer_message,
                                  answer_question, closest_examples, same_result, validate)

TABLES = ["reviews", "opinions"]


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE reviews (review_id INTEGER, stars REAL)")
    c.executemany("INSERT INTO reviews VALUES (?, ?)", [(1, 1.0), (2, 5.0), (3, 5.0)])
    return c


@pytest.mark.parametrize("sql", [
    "DELETE FROM reviews",
    "DROP TABLE reviews",
    "UPDATE reviews SET stars = 5",
    "SELECT 1; DROP TABLE reviews",
    "SELECT * FROM secrets",
    "ATTACH DATABASE 'x.db' AS x",
    "PRAGMA table_info(reviews)",
])
def test_unsafe_queries_are_refused(sql):
    with pytest.raises(UnsafeSQL):
        validate(sql, TABLES)


def test_a_row_limit_is_added_when_missing():
    assert validate("SELECT * FROM reviews", TABLES, row_limit=7).endswith("LIMIT 7")
    assert validate("SELECT * FROM reviews LIMIT 3", TABLES).endswith("LIMIT 3")


def test_a_named_subquery_is_not_an_unknown_table():
    validate("WITH five AS (SELECT * FROM reviews WHERE stars = 5) SELECT COUNT(*) FROM five", TABLES)


def test_results_match_with_extra_columns_and_other_names():
    gold = pd.DataFrame({"x": ["Food", "Service"], "n": [3, 2]})
    assert same_result(pd.DataFrame({"topic": ["Service", "Food"], "count": [2, 3], "extra": [0, 0]}), gold)
    assert not same_result(pd.DataFrame({"topic": ["Service", "Food"], "count": [2, 3]}), gold, ordered=True)
    assert not same_result(pd.DataFrame({"topic": ["Food", "Service"], "count": [3, 9]}), gold)


def test_numbers_match_at_two_decimals():
    assert same_result(pd.DataFrame({"a": [2.3333]}), pd.DataFrame({"b": [2.33]}))
    assert same_result(pd.DataFrame({"a": [249]}), pd.DataFrame({"b": [249.0]}))


def test_a_failed_query_is_repaired_once(con):
    replies = iter([{"sql": "SELECT COUNT(*) FROM review"}, {"sql": "SELECT COUNT(*) FROM reviews"}, {"answer": "3 reviews."}])
    res = answer_question("How many reviews?", con, "system", [], lambda s, u: next(replies), TABLES)
    assert res.error is None and res.rows.iloc[0, 0] == 3 and res.answer == "3 reviews." and len(res.tries) == 2


def test_the_model_can_say_the_data_cannot_answer(con):
    res = answer_question("Revenue?", con, "system", [], lambda s, u: {"sql": None, "reason": "no sales data"}, TABLES)
    assert res.cannot_answer == "no sales data" and res.rows is None


def test_closest_examples_pick_by_meaning():
    examples = [{"question": "a"}, {"question": "b"}, {"question": "c"}]
    fake = {"q": [1, 0], "a": [0, 1], "b": [1, 0], "c": [0.6, 0.8]}
    embed = lambda texts: np.array([fake[t] for t in texts], dtype=float)
    assert [e["question"] for e in closest_examples("q", examples, embed, k=2)] == ["b", "c"]


def test_answer_prompt_v2_adds_only_the_keyword_rule():
    assert ANSWER_SYSTEM is ANSWER_SYSTEM_V4
    assert "Do not leave out any important keyword of the question." in ANSWER_SYSTEM_V2
    assert ANSWER_SYSTEM_V2.replace(" Do not leave out any important keyword of the question.", "") == ANSWER_SYSTEM_V1


def test_the_answer_step_uses_the_prompt_it_is_given(con):
    seen = []
    replies = iter([{"sql": "SELECT COUNT(*) AS reviews FROM reviews"}, {"answer": "3 reviews."}])
    ask = lambda s, u: seen.append((s, u)) or next(replies)
    res = answer_question("How many reviews?", con, "system", [], ask, TABLES, answer_system=ANSWER_SYSTEM_V2, show_query=False)
    assert seen[1] == (ANSWER_SYSTEM_V2, answer_message("How many reviews?", res.rows))
    assert seen[1][1].splitlines() == ["Question: How many reviews?", "", "Query result (CSV):", "reviews", "3"]


def test_answer_prompt_v3_gets_the_query(con):
    assert "gives the query that made the result" in ANSWER_SYSTEM_V3
    seen = []
    replies = iter([{"sql": "SELECT COUNT(*) AS reviews FROM reviews WHERE stars = 1"}, {"answer": "1 one-star review."}])
    ask = lambda s, u: seen.append((s, u)) or next(replies)
    res = answer_question("How many 1-star reviews?", con, "system", [], ask, TABLES, answer_system=ANSWER_SYSTEM_V3, show_query=True)
    assert seen[1][0] == ANSWER_SYSTEM_V3
    assert seen[1][1].splitlines()[:5] == ["Question: How many 1-star reviews?", "", "Query:", res.sql, ""]
    assert "Query:" not in answer_message("q", res.rows)


def test_answer_prompt_v4_asks_for_plain_words():
    assert "Do not describe the query itself." in ANSWER_SYSTEM_V4 and "in plain words" in ANSWER_SYSTEM_V4
    assert ANSWER_SYSTEM_V4.startswith(ANSWER_SYSTEM_V1.split(" Return JSON")[0])


def test_the_default_answer_step_is_v4_with_the_query(con):
    seen = []
    replies = iter([{"sql": "SELECT COUNT(*) AS reviews FROM reviews WHERE stars = 1"}, {"answer": "1 one-star review."}])
    ask = lambda s, u: seen.append((s, u)) or next(replies)
    res = answer_question("How many 1-star reviews?", con, "system", [], ask, TABLES)
    assert seen[1] == (ANSWER_SYSTEM_V4, answer_message("How many 1-star reviews?", res.rows, res.sql))
