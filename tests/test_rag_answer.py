"""Tests for the RAG answer step (step 6). Reviews and opinions here are made up, and the model is a fake: no API calls."""
import numpy as np
import pandas as pd
import pytest

from kfc_absa.database import build_database, connect
from kfc_absa.rag_answer import (ANSWER_SYSTEM, ANSWER_SYSTEM_V1, ANSWER_SYSTEM_V2, ANSWER_SYSTEM_V3, CHECK_SYSTEM, NOT_FOUND, SHORT_ANSWER, answer, answer_length, check,
                                  cited_ids, is_enough, sources, user_message)

REVIEWS = pd.DataFrame([
    {"id": 1, "restaurant": "Place A", "rating": 2.0, "iso_date": "2026-01-05T10:00:00Z", "text": "x", "food": None, "service": None, "atmosphere": None},
    {"id": 2, "restaurant": "Place A", "rating": 5.0, "iso_date": "2026-02-07T12:00:00Z", "text": "y", "food": None, "service": None, "atmosphere": None},
])
OPINIONS = pd.DataFrame([
    {"id": 1, "n": 1, "opinion": "The customer waited a long time for the food.", "evidence": ["we waited ages"], "sentiment": "negative", "aspects": ["Service"]},
    {"id": 1, "n": 2, "opinion": "The burger was cold.", "evidence": ["burger cold", "really cold"], "sentiment": "negative", "aspects": ["Food"]},
    {"id": 2, "n": 1, "opinion": "The order came late.", "evidence": ["came via Wolt, late"], "sentiment": "negative", "aspects": ["Delivery & takeout"]},
])
TOPICS = {"Food": "f", "Service": "s", "Delivery & takeout": "d"}


@pytest.fixture
def con(tmp_path):
    path = tmp_path / "t.db"
    build_database(path, REVIEWS, OPINIONS, TOPICS, np.eye(3, dtype=np.float32), {"embedding_model": "made-up-model"})
    c = connect(path)
    yield c
    c.close()


def found(*ids):
    texts = {1: "The customer waited a long time for the food.", 2: "The burger was cold.", 3: "The order came late."}
    return pd.DataFrame({"opinion_id": list(ids), "opinion": [texts[i] for i in ids], "score": [0.9] * len(ids)})


def test_sources_keep_search_order_and_add_review_fields(con):
    src = sources(con, found(3, 2))
    assert src["opinion_id"].tolist() == [3, 2]
    assert src.iloc[1]["quotes"] == ["burger cold", "really cold"]
    assert src.iloc[0][["review_id", "stars", "date"]].tolist() == [2, 5.0, "2026-02-07"]


def test_user_message_shows_id_quotes_stars_and_date(con):
    msg = user_message("Was the food cold?", sources(con, found(2)))
    assert msg == ('Question: Was the food cold?\n\nOpinions:\n'
                   '[2] The burger was cold. Customer\'s words: "burger cold" / "really cold" (stars: 2, date: 2026-01-05)')


def test_user_message_names_the_filter_so_the_model_knows_which_reviews_were_searched(con):
    msg = user_message("How is the service?", sources(con, found(2)), {"stars": (4, None)})
    assert msg.startswith("Question: How is the service?\nThe search used only: reviews with 4 stars or more.\n\nOpinions:\n[2] ")


def test_answer_passes_the_filter_to_the_model(con):
    seen = {}

    def ask(system, user):
        seen["user"] = user
        return {"found": False, "answer": "", "cited": []}

    answer("How is the service?", sources(con, found(2)), ask, {"sentiment": ["negative"]})
    assert "The search used only: negative opinions." in seen["user"]


def test_the_rules_forbid_a_no_from_missing_opinions():
    assert 'never answer "no" only because no opinion says "yes"' in ANSWER_SYSTEM_V2
    assert "A missing\n  opinion proves nothing." in ANSWER_SYSTEM_V3


def test_the_default_rules_are_v3_with_reasoned_points():
    assert ANSWER_SYSTEM is ANSWER_SYSTEM_V3 and '"why"' in ANSWER_SYSTEM


def test_the_first_rules_can_still_be_used_for_comparison(con):
    seen = {}

    def ask(system, user):
        seen["system"] = system
        return {"found": False, "answer": "", "cited": []}

    for old in (ANSWER_SYSTEM_V1, ANSWER_SYSTEM_V2):
        answer("Was the food cold?", sources(con, found(2)), ask, system=old)
        assert seen["system"] == old != ANSWER_SYSTEM


def test_ids_are_read_from_the_text_in_order_of_first_use():
    assert cited_ids("Cold food [2][1], late order [3], cold again [2].") == [2, 1, 3]
    assert cited_ids("no citations") == []


def test_a_good_answer_passes(con):
    reply = {"found": True, "points": [{"point": "The burger was cold.", "ids": [2], "why": "Opinion 2 says so."}],
             "answer": "The burger was cold [2].", "cited": [2]}
    a = answer("Was the food cold?", sources(con, found(2, 1)), lambda system, user: reply)
    assert a.found and a.text == "The burger was cold [2]." and a.cited == [2] and a.problems == []


def test_the_model_gets_the_rules_and_the_sources(con):
    seen = {}

    def ask(system, user):
        seen.update(system=system, user=user)
        return {"found": False, "answer": "", "cited": []}

    answer("Was the food cold?", sources(con, found(2)), ask)
    assert seen["system"] == ANSWER_SYSTEM and "[2] The burger was cold." in seen["user"]


def test_no_sources_means_not_found_without_a_model_call(con):
    never = lambda system, user: pytest.fail("the model should not be called")
    a = answer("Was the food cold?", sources(con, found()), never)
    assert not a.found and a.text == NOT_FOUND and a.problems == []


def test_found_false_gives_the_fixed_not_found_text():
    assert check({"found": False, "answer": "", "cited": []}, {1, 2}) == (False, NOT_FOUND, [], [])


def test_an_invented_citation_is_reported():
    found_, text, cited, problems = check({"found": True, "answer": "Cold [2] and dirty [9].", "cited": [2, 9]}, {1, 2})
    assert found_ and cited == [2]
    assert problems == ["cites ids that are not among the sources: [9]"]


def test_an_answer_without_citations_is_reported():
    _, _, cited, problems = check({"found": True, "answer": "The food was cold.", "cited": []}, {1, 2})
    assert cited == [] and "the answer cites no source" in problems


def test_a_cited_list_that_differs_from_the_text_is_reported():
    _, _, _, problems = check({"found": True, "answer": "Cold [2].", "cited": [1, 2]}, {1, 2})
    assert problems == ["the 'cited' list [1, 2] differs from the ids in the text [2]"]


@pytest.mark.parametrize("reply", [None, "not json", {"found": True, "answer": ""}])
def test_a_broken_reply_never_becomes_an_answer(reply):
    found_, text, _, problems = check(reply, {1, 2})
    assert not found_ and text == NOT_FOUND and problems


@pytest.mark.parametrize("question, short", [
    ("Was the food cold?", True), ("  did the staff help?", True), ("Is there parking?", True),
    ("What do people say about the fries?", False), ("How many people complained?", False), ("Mitä ihmiset sanovat?", False),
    ("Island chicken: what do people think?", False), ("Isn't the food cold?", True), ("Doesn’t anyone clean?", True),
    ("Won't they fix the kiosk?", True)])
def test_answer_length_is_short_only_for_yes_no_questions(question, short):
    assert answer_length(question) == (SHORT_ANSWER if short else "")


def test_answer_length_line_comes_after_the_filter_line(con):
    msg = user_message("Was it cold?", sources(con, found(2)), {"stars": (4, None)}, SHORT_ANSWER)
    assert msg.startswith(f"Question: Was it cold?\nThe search used only: reviews with 4 stars or more.\n{SHORT_ANSWER}\n\nOpinions:\n")


def test_answer_passes_the_length_to_the_model(con):
    seen = {}

    def ask(system, user):
        seen["user"] = user
        return {"found": False, "answer": "", "cited": []}

    answer("Was it cold?", sources(con, found(2)), ask, length=SHORT_ANSWER)
    assert SHORT_ANSWER in seen["user"]


@pytest.mark.parametrize("reply, enough, problems", [
    ({"enough": "yes", "reason": "r"}, True, 0), ({"enough": "no", "reason": "r"}, False, 0),
    ({"enough": "maybe"}, True, 1), (None, True, 1)])
def test_is_enough_reads_the_check_and_answers_anyway_when_unclear(con, reply, enough, problems):
    seen = {}

    def ask(system, user):
        seen["system"] = system
        return reply

    ok, _, found_problems = is_enough("Was it cold?", sources(con, found(2)), ask)
    assert (ok, len(found_problems), seen["system"]) == (enough, problems, CHECK_SYSTEM)


def test_is_enough_without_sources_makes_no_call(con):
    def ask(system, user):
        raise AssertionError("no call expected")

    assert is_enough("Was it cold?", sources(con, found()), ask) == (False, None, [])


def test_v3_reply_with_reasoned_points_passes(con):
    def ask(system, user):
        assert system == ANSWER_SYSTEM_V3
        return {"found": True, "points": [{"point": "One burger was cold.", "ids": [2], "why": "Opinion 2 says the burger was cold."}],
                "answer": "One customer says the burger was cold [2].", "cited": [2]}

    a = answer("Was it cold?", sources(con, found(2, 3)), ask)
    assert a.found and a.cited == [2] and a.problems == []


@pytest.mark.parametrize("points, problem", [
    ([], "no points"),
    ([{"point": "p", "ids": [], "why": "w"}], "point 1 has no ids"),
    ([{"point": "p", "ids": [2], "why": " "}], "point 1 has no reason"),
    ([{"point": "p", "ids": [2, 99], "why": "w"}], "not among the sources: [99]"),
    ([{"point": "p", "ids": [3], "why": "w"}], "no point gives a reason for: [2]")])
def test_v3_points_problems_are_reported(points, problem):
    from kfc_absa.rag_answer import check_points
    reply = {"found": True, "points": points, "answer": "One customer says so [2].", "cited": [2]}
    assert any(problem in p for p in check_points(reply, {2, 3}))


def test_check_points_ignores_v2_replies_and_not_found():
    from kfc_absa.rag_answer import check_points
    assert check_points({"found": True, "answer": "x [2]", "cited": [2]}, {2}) == []
    assert check_points({"found": False, "points": [], "answer": ""}, {2}) == []


def test_a_v3_answer_without_points_is_reported(con):
    from kfc_absa.rag_answer import ANSWER_SYSTEM_V2
    reply = {"found": True, "answer": "The burger was cold [2].", "cited": [2]}
    a = answer("Was the food cold?", sources(con, found(2)), lambda system, user: reply)
    assert "found is true but there are no points" in a.problems
    a2 = answer("Was the food cold?", sources(con, found(2)), lambda system, user: reply, system=ANSWER_SYSTEM_V2)
    assert a2.problems == []


def test_point_ids_that_are_not_whole_numbers_are_reported():
    from kfc_absa.rag_answer import check_points
    reply = {"found": True, "points": [{"point": "p", "ids": [2, "abc"], "why": "w"}], "answer": "x [2].", "cited": [2]}
    assert any("not whole numbers: ['abc']" in p for p in check_points(reply, {2}))


def test_a_copy_of_the_v3_rules_still_needs_points(con):
    from kfc_absa.rag_answer import ANSWER_SYSTEM_V3
    copy = "".join(list(ANSWER_SYSTEM_V3))        # equal text, a different string object
    reply = {"found": True, "answer": "The burger was cold [2].", "cited": [2]}
    a = answer("Was the food cold?", sources(con, found(2)), lambda system, user: reply, system=copy)
    assert "found is true but there are no points" in a.problems


def test_a_digit_like_id_that_is_not_a_number_is_reported_not_a_crash():
    from kfc_absa.rag_answer import check_points
    reply = {"found": True, "points": [{"point": "p", "ids": [2, "\u00b2"], "why": "w"}], "answer": "x [2].", "cited": [2, "\u00b2"]}
    assert any("not whole numbers" in p for p in check_points(reply, {2}))
    assert check(reply, {2})[0] is True


def test_an_answer_that_is_not_text_is_reported_not_a_crash():
    found_, text, cited, problems = check({"found": True, "answer": ["The burger was cold [2]."], "cited": [2]}, {2})
    assert found_ is False and problems == ["the answer is not text: list"]


def test_an_unknown_cited_id_is_reported_once():
    from kfc_absa.rag_answer import check_points
    reply = {"found": True, "points": [{"point": "p", "ids": [2], "why": "w"}], "answer": "x [2] y [99].", "cited": [2, 99]}
    assert check_points(reply, {2}) == [] and any("not among the sources: [99]" in p for p in check(reply, {2})[3])


def test_is_enough_reads_yes_and_no_in_any_case(con):
    enough, _, problems = is_enough("Q?", sources(con, found(2)), lambda s, u: {"enough": " No "})
    assert enough is False and problems == []


def test_a_not_found_reply_with_an_empty_list_is_not_a_problem():
    assert check({"found": False, "answer": [], "cited": []}, {2}) == (False, NOT_FOUND, [], [])


def test_found_given_as_text_is_read_as_its_value():
    assert check({"found": "false", "answer": ""}, {2}) == (False, NOT_FOUND, [], [])
    assert check({"found": "True", "answer": "Cold [2].", "cited": [2]}, {2})[0] is True


def test_a_cited_value_that_is_not_a_list_is_reported_not_a_crash():
    found_, text, cited, problems = check({"found": True, "answer": "Cold [2].", "cited": 2}, {2})
    assert cited == [2] and any("not a list" in p for p in problems)


def test_found_as_other_text_is_kept_and_reported():
    found_, text, cited, problems = check({"found": "yes", "answer": "Cold [2].", "cited": [2]}, {2})
    assert found_ is True and cited == [2] and problems == ["found is not true or false: 'yes'"]
