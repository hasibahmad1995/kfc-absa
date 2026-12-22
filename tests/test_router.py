"""Tests for the router. No model is called: the replies and the two paths are written by hand."""
import pytest

from kfc_absa import router
from kfc_absa.rag_answer import Answer
from kfc_absa.router import ROUTES, answer, check_route, reply_schema
from kfc_absa.text_to_sql import Result


def test_the_reply_shape_allows_only_the_4_routes_and_needs_a_reason():
    schema = reply_schema()["schema"]
    assert schema["properties"]["route"]["enum"] == ["opinions", "numbers", "both", "neither"]
    assert schema["required"] == ["route", "reason"]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("route", ROUTES)
def test_a_known_route_passes(route):
    assert check_route({"route": route, "reason": "because"}) == (route, "because", [])


def test_case_and_spaces_in_the_route_are_ignored():
    assert check_route({"route": " Both ", "reason": "x"})[0] == "both"


@pytest.mark.parametrize("reply", [None, "both", {"route": "maybe", "reason": "x"}, {"reason": "x"}, {"route": 3, "reason": "x"}])
def test_a_broken_reply_gives_no_route(reply):
    route, _, problems = check_route(reply)
    assert route is None and problems


def test_a_missing_reason_is_reported_but_the_route_is_kept():
    assert check_route({"route": "numbers", "reason": " "}) == ("numbers", "", ["no reason given"])


def paths():
    calls = []

    def numbers(q):
        calls.append("numbers")
        return Result(q, sql="SELECT 1", answer="12 negative Service opinions in 2024.")

    def opinions(q):
        calls.append("opinions")
        return Answer(q, text="Two customers waited long [5][9].", found=True, cited=[5, 9])
    return calls, numbers, opinions


def test_both_runs_both_paths_and_shows_both_parts():
    calls, numbers, opinions = paths()
    out = answer("q", "both", "it asks what appears most", numbers, opinions)
    assert calls == ["numbers", "opinions"]
    assert "12 negative Service opinions in 2024." in out.text and "Two customers waited long [5][9]." in out.text
    assert out.text.index("From the database") < out.text.index("From the opinions")


@pytest.mark.parametrize("route, expected", [("numbers", ["numbers"]), ("opinions", ["opinions"]), ("neither", []), (None, [])])
def test_each_route_runs_only_its_paths(route, expected):
    calls, numbers, opinions = paths()
    out = answer("q", route, "r", numbers, opinions)
    assert calls == expected
    assert (out.numbers is not None) == ("numbers" in expected) and (out.opinions is not None) == ("opinions" in expected)


def test_neither_says_why_and_no_route_says_so():
    _, numbers, opinions = paths()
    assert answer("q", "neither", "It asks about other restaurants.", numbers, opinions).text == (
        "The reviews cannot answer this question. It asks about other restaurants.")
    assert answer("q", None, "", numbers, opinions).text == router.NOT_ROUTED


def test_the_numbers_part_says_when_the_database_cannot_answer_or_failed():
    assert router.numbers_text(Result("q", cannot_answer="no such column")) == "The database cannot answer this: no such column"
    assert router.numbers_text(Result("q", error="OperationalError: x")) == "The database query failed."


def test_the_cache_settings_change_with_the_prompt():
    assert router.router_settings() == router.router_settings()
    assert router.router_settings() != router.router_settings(system=router.router_system() + " ")
