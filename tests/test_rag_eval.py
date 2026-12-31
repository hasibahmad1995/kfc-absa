"""Tests for the RAG test-question tools (notebook 09) and for searching with vectors from another embedding model.
Reviews and opinions here are made up."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kfc_absa.database import build_database, connect
from kfc_absa.rag_answer import sources
from kfc_absa.rag_eval import GRADE_POINTS_V1, check_grade, grade_message, load_questions, pool, precision_at_k, recall_at_k
from kfc_absa.rag_search import sqlite_vectors, vector_search

REVIEWS = pd.DataFrame([
    {"id": 1, "restaurant": "Place A", "rating": 2.0, "iso_date": "2026-01-05T10:00:00Z", "text": "x", "food": None, "service": None, "atmosphere": None},
])
OPINIONS = pd.DataFrame([
    {"id": 1, "n": 1, "opinion": "The wait was long.", "evidence": ["long wait"], "sentiment": "negative", "aspects": ["Service"]},
    {"id": 1, "n": 2, "opinion": "The burger was cold.", "evidence": ["cold"], "sentiment": "negative", "aspects": ["Food"]},
    {"id": 1, "n": 3, "opinion": "The fries were good.", "evidence": ["good fries"], "sentiment": "positive", "aspects": ["Food"]},
])


@pytest.fixture
def con(tmp_path):
    path = tmp_path / "t.db"
    build_database(path, REVIEWS, OPINIONS, {"Food": "f", "Service": "s"}, np.eye(3, dtype=np.float32), {"embedding_model": "made-up"})
    c = connect(path)
    yield c
    c.close()


def test_vector_search_can_use_vectors_from_another_model(con):
    other = ([1, 2, 3], np.array([[0, 1], [1, 0], [0.6, 0.8]], dtype=np.float32))     # a made-up 2-number model
    embed_other = lambda texts: np.array([[1.0, 0.0]])
    assert vector_search(con, "q", embed_other, k=3, store=other)["opinion_id"].tolist() == [2, 3, 1]
    stored = lambda texts: np.array([[0.0, 0.0, 1.0]])                                  # the stored vectors are the identity
    assert vector_search(con, "q", stored, k=1)["opinion_id"].tolist() == [3]


def test_vector_search_with_another_model_still_filters(con):
    other = ([1, 2, 3], np.array([[0, 1], [1, 0], [0.6, 0.8]], dtype=np.float32))
    found = vector_search(con, "q", lambda texts: np.array([[1.0, 0.0]]), k=3, filters={"topics": ["Service"]}, store=other)
    assert found["opinion_id"].tolist() == [1]


def test_mmr_vectors_come_from_the_same_store(con):
    other = ([1, 2, 3], np.array([[0, 1], [1, 0], [0.6, 0.8]], dtype=np.float32))
    assert sqlite_vectors(con, other)([3, 1]).tolist() == [[0.6000000238418579, 0.800000011920929], [0.0, 1.0]]


def write(tmp_path, text):
    path = tmp_path / "q.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_questions_load_with_filter_ranges_as_tuples(tmp_path):
    qs = load_questions(write(tmp_path, '- {id: 1, question: "Q?", type: yes_no, filters: {stars: [4, null], sentiment: [negative]}}\n'
                                         '- {id: 2, question: "R?", type: no_answer}\n'))
    assert qs[0]["filters"] == {"stars": (4, None), "sentiment": ["negative"]} and "filters" not in qs[1]


@pytest.mark.parametrize("text, message", [
    ('- {id: 1, question: "Q?", type: maybe}\n', "unknown type"),
    ('- {id: 1, question: "Q?", type: yes_no}\n- {id: 1, question: "R?", type: yes_no}\n', "unique"),
    ('- {id: 1, question: "Q?", type: yes_no, filters: {sentiment: [angry]}}\n', "Unknown sentiment"),
])
def test_bad_questions_are_refused(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_questions(write(tmp_path, text))


def test_the_real_test_questions_load():
    qs = load_questions(Path(__file__).resolve().parents[1] / "data/labels/rag_test_questions.yaml")
    assert len(qs) == len({q["id"] for q in qs}) >= 30


def test_pool_joins_all_setups_and_hides_their_order():
    assert pool({"a": [7, 3, 5], "b": [5, 9], "c": []}) == [3, 5, 7, 9]


def test_recall_and_precision_at_k():
    found, right = [4, 1, 8, 2], {1, 2, 3}
    assert recall_at_k(found, right, 2) == pytest.approx(1 / 3)
    assert recall_at_k(found, right, 4) == pytest.approx(2 / 3)
    assert precision_at_k(found, right, 2) == pytest.approx(1 / 2)
    assert recall_at_k(found, set(), 2) is None and precision_at_k([], right, 2) is None


def test_clean_labels_pass():
    from kfc_absa.rag_eval import check_labels
    reply = {"labels": [{"id": 3, "label": "yes"}, {"id": 5, "label": "no"}]}
    assert check_labels(reply, [3, 5]) == ({3: True, 5: False}, [])


@pytest.mark.parametrize("reply, problem", [
    (None, "no usable labels from the model"),
    ({"labels": [{"id": 3, "label": "yes"}]}, "no label for ids [5]"),
    ({"labels": [{"id": 3, "label": "yes"}, {"id": 5, "label": "maybe"}]}, "id 5: label 'maybe' is not yes or no"),
    ({"labels": [{"id": 3, "label": "yes"}, {"id": 5, "label": "no"}, {"id": 9, "label": "no"}]}, "id 9 is not in the pool"),
    ({"labels": [{"id": 3, "label": "yes"}, {"id": 3, "label": "no"}, {"id": 5, "label": "no"}]}, "id 3 labelled more than once"),
])
def test_bad_labels_are_reported_not_guessed(reply, problem):
    from kfc_absa.rag_eval import check_labels
    labels, problems = check_labels(reply, [3, 5])
    assert problem in problems and all(labels.get(i) is not None for i in labels)
    if "more than once" in problem:
        assert 3 not in labels


def test_grade_message_shows_question_filter_answer_and_cited_opinions(con):
    cited = sources(con, pd.DataFrame({"opinion_id": [2], "opinion": ["x"]}))
    msg = grade_message("Was it cold?", "Yes, one burger was cold [2].", cited, {"stars": (None, 2)})
    assert msg.startswith("Question: Was it cold?\nThe search used only: reviews with 2 stars or fewer.\n\n"
                          "Answer: Yes, one burger was cold [2].\n\nOpinions the assistant was given:\n[2] x ")
    v1 = grade_message("Was it cold?", "Yes [2].", cited, heading="Opinions the answer cites")
    assert "\n\nOpinions the answer cites:\n[2] x " in v1


def test_clean_grade_passes():
    grade, problems = check_grade({"supported": "no", "unsupported": ["It was cold."], "overreach": "no"})
    assert grade == {"supported": False, "overreach": False, "unsupported": ["It was cold."]} and problems == []
    grade, problems = check_grade({"supported": "yes", "overreach": "no", "direct": "yes"}, GRADE_POINTS_V1)
    assert grade["direct"] is True and problems == []


@pytest.mark.parametrize("reply, problem", [(None, "no usable grade"), ({"supported": "yes", "overreach": "maybe", "direct": "yes"}, "overreach")])
def test_bad_grades_are_reported(reply, problem):
    grade, problems = check_grade(reply)
    assert "overreach" not in grade and any(problem in p for p in problems)


def test_v3_grade_reads_overreach_and_where():
    from kfc_absa.rag_eval import GRADE_POINTS_V3
    grade, problems = check_grade({"overreach": "yes", "where": ["Most customers"]}, GRADE_POINTS_V3)
    assert grade == {"overreach": True, "unsupported": ["Most customers"]} and problems == []


def _written(askers=None, kinds=None):
    from kfc_absa.rag_eval import ASKERS, QUESTION_KINDS, QUESTIONS_PER_ASKER
    askers = askers or [a for a in ASKERS for _ in range(QUESTIONS_PER_ASKER)]
    kinds = kinds or [list(QUESTION_KINDS) for _ in askers]
    return {"questions": [{"question": f"question {n}?", "asker": a, "kinds": k, "style": "plain"}
                          for n, (a, k) in enumerate(zip(askers, kinds))]}


def test_written_questions_that_follow_the_plan_pass():
    from kfc_absa.rag_eval import check_written_questions
    questions, problems = check_written_questions(_written())
    assert len(questions) == 48 and problems == []


def test_written_questions_problems_are_reported():
    from kfc_absa.rag_eval import check_written_questions
    reply = _written()
    reply["questions"][1]["question"] = "Question 0?"                      # a repeat, case ignored
    reply["questions"][2]["asker"] = "chef"
    reply["questions"][3]["kinds"] = ["simple", "made up"]
    reply["questions"][4]["question"] = "Was the food   cold?"              # an earlier question, spaces ignored
    questions, problems = check_written_questions(reply, earlier=["Was the food cold?"])
    assert len(questions) == 46
    for expected in ("question 2 is a repeat", "question 5 is a repeat", "unknown asker: 'chef'", "unknown kinds: ['made up']",
                     "restaurant manager: 5 questions, not 8"):
        assert any(expected in p for p in problems), expected


def test_kinds_must_each_be_covered_often_enough():
    from kfc_absa.rag_eval import QUESTION_KINDS, check_written_questions
    reply = _written(kinds=[["simple"] for _ in range(48)])
    _, problems = check_written_questions(reply)
    assert sum("is covered 0 times" in p for p in problems) == len(QUESTION_KINDS) - 1


def test_no_usable_reply():
    from kfc_absa.rag_eval import check_written_questions
    assert check_written_questions(None) == ([], ["no usable list of questions from the model"])


def test_short_kind_names_are_read_as_the_full_ones():
    from kfc_absa.rag_eval import check_written_questions
    reply = _written()
    reply["questions"][0]["kinds"] = ["Condition", "counting/ranking", "outside reviews", "counting"]
    questions, problems = check_written_questions(reply)
    assert questions[0]["kinds"] == ["with a condition", "counting or ranking", "outside the reviews"] and problems == []


def test_bootstrap_of_equal_results_is_zero():
    from kfc_absa.rag_eval import paired_bootstrap
    b = paired_bootstrap([1, 0, 1], [1, 0, 1], n=500)
    assert b["difference"] == b["low"] == b["high"] == 0 and b["same"] == 1


def test_bootstrap_when_one_is_always_higher():
    from kfc_absa.rag_eval import paired_bootstrap
    b = paired_bootstrap([0, 0, 0, 0], [1, 1, 1, 1], n=500)
    assert b["difference"] == 4 and b["low"] == b["high"] == 4 and b["second higher"] == 1


def test_bootstrap_range_contains_the_real_difference_and_is_repeatable():
    from kfc_absa.rag_eval import paired_bootstrap
    first, second = [1, 0, 1, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 0, 0, 1]
    b = paired_bootstrap(first, second, n=2000)
    assert b["low"] <= b["difference"] == -1 <= b["high"] and b == paired_bootstrap(first, second, n=2000)
    assert abs(b["second higher"] + b["second lower"] + b["same"] - 1) < 1e-9


def test_bootstrap_needs_the_same_questions():
    from kfc_absa.rag_eval import paired_bootstrap
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])


def test_a_null_filter_range_is_dropped_not_a_crash(tmp_path):
    qs = load_questions(write(tmp_path, '- {id: 1, question: "Q?", type: yes_no, filters: {stars: null, sentiment: [negative]}}\n'))
    assert qs[0]["filters"] == {"sentiment": ["negative"]}


def test_a_label_without_a_usable_id_is_reported_not_a_crash():
    from kfc_absa.rag_eval import check_labels
    labels, problems = check_labels({"labels": [{"id": [3], "label": "yes"}, {"id": 5, "label": "no"}]}, [3, 5])
    assert labels == {5: False} and any("no usable id" in p for p in problems) and "no label for ids [3]" in problems


def test_askers_are_read_without_case_or_spaces():
    from kfc_absa.rag_eval import check_written_questions
    reply = _written()
    reply["questions"][0]["asker"] = " Restaurant Manager "
    questions, problems = check_written_questions(reply)
    assert problems == [] and questions[0]["asker"] == "restaurant manager"


def test_same_prompts_keeps_the_text_and_stops_when_it_changes():
    from kfc_absa.rag_eval import same_prompts
    saved = {}
    assert same_prompts(saved, {"v2": "rules A"}) is True and saved == {"prompt text: v2": "rules A"}
    assert same_prompts(saved, {"v2": "rules A"}) is False
    with pytest.raises(ValueError, match="'v2' has changed"):
        same_prompts(saved, {"v2": "rules B"})


def test_unquoted_dates_are_read_as_text(tmp_path):
    qs = load_questions(write(tmp_path, '- {id: 1, question: "Q?", type: yes_no, filters: {date: [2025-01-01, 2025-12-31]}}\n'))
    assert qs[0]["filters"]["date"] == ("2025-01-01", "2025-12-31")


def test_v3_grade_keeps_where_when_unsupported_is_empty():
    from kfc_absa.rag_eval import GRADE_POINTS_V3, check_grade
    grade, problems = check_grade({"overreach": "yes", "unsupported": [], "where": ["Most customers"]}, GRADE_POINTS_V3)
    assert grade["unsupported"] == ["Most customers"] and problems == []


def test_labels_read_text_ids_and_any_case():
    from kfc_absa.rag_eval import check_labels
    labels, problems = check_labels({"labels": [{"id": "3", "label": "Yes"}, {"id": 5, "label": "NO"}]}, [3, 5])
    assert labels == {3: True, 5: False} and problems == []


def test_grades_read_yes_and_no_in_any_case():
    from kfc_absa.rag_eval import GRADE_POINTS_V3, check_grade
    grade, problems = check_grade({"overreach": "Yes", "where": ["Most"]}, GRADE_POINTS_V3)
    assert grade["overreach"] is True and problems == []


@pytest.mark.parametrize("text, message", [
    ('- {id: 1, question: "Q?", type: yes_no, filters: {stars: 4}}\n', "stars must be a list of two values"),
    ('- {id: 1, question: "Q?", type: yes_no, filters: {date: "2025-01-01"}}\n', "date must be a list of two values"),
    ('- {id: 1, question: "Q?"}\n', "has no type"),
])
def test_badly_shaped_questions_are_refused_clearly(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_questions(write(tmp_path, text))


@pytest.mark.parametrize("text, message", [
    ("", "must be a list of questions"),
    ('- {id: 1, question: "Q?", type: yes_no, filters: [stars, 4]}\n', "filters must be a mapping"),
])
def test_files_of_the_wrong_shape_are_refused_clearly(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        load_questions(write(tmp_path, text))


def test_kinds_given_as_one_text_are_kept():
    from kfc_absa.rag_eval import check_written_questions
    reply = _written()
    reply["questions"][0]["kinds"] = "simple"
    questions, _ = check_written_questions(reply)
    assert questions[0]["kinds"] == ["simple"]


def test_bootstrap_refuses_missing_values():
    from kfc_absa.rag_eval import paired_bootstrap
    with pytest.raises(ValueError, match="no missing values"):
        paired_bootstrap([1, None, 0], [0, 1, 0])
