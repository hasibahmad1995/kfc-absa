"""The answer paths, offline, on the project's database (skipped if it is not built): the model calls are fakes."""
import pytest

from kfc_absa.config import DB_PATH

pytestmark = pytest.mark.skipif(not DB_PATH.exists(), reason="the database is not built")


def paths(monkeypatch, route, trace, calls, search_neither=False):
    from kfc_absa import answer_paths as ap
    from kfc_absa.database import connect
    from kfc_absa.text_to_sql import connect_read_only
    monkeypatch.setattr(ap, "ask_router", lambda client, q, system: ({"route": route, "reason": "because"}, []))
    record = lambda name, user, make: (calls.append(name), make())[1]
    return ap.answer_paths(connect(DB_PATH), connect_read_only(DB_PATH), None, None, None, None, "2026-12-24", call=record,
                           trace=trace, search_neither=search_neither)


def test_the_neither_route_runs_no_path_and_the_trace_has_the_route(monkeypatch):
    from kfc_absa.router import NEITHER
    trace, calls = [], []
    out = paths(monkeypatch, "neither", trace, calls)("How much money does it make?")
    assert out.text.startswith(NEITHER) and calls == ["router v3"]
    assert trace == [{"question": "How much money does it make?", "route": "neither", "reason": "because",
                      "router_from_cache": False, "router_problems": []}]


def test_the_prompts_are_built_from_the_database():
    from kfc_absa.answer_paths import prompts
    from kfc_absa.database import connect
    from kfc_absa.text_to_sql import connect_read_only
    texts = prompts(connect(DB_PATH), connect_read_only(DB_PATH), "2026-12-24")
    assert set(texts) == {"router v3", "planner", "sql v2", "sql answer v4", "answer v3"} and "2026-12-24" in texts["planner"]


def test_the_sql_prompt_v2_has_the_sentiment_split_and_v1_does_not():
    from kfc_absa.answer_paths import SQL_V1, prompts
    from kfc_absa.database import connect
    from kfc_absa.text_to_sql import connect_read_only
    con, ro = connect(DB_PATH), connect_read_only(DB_PATH)
    assert "each review in exactly one group, so the shares add up to 100%" in prompts(con, ro, "2026-12-24")["sql v2"]
    assert "each review in exactly one group" not in prompts(con, ro, "2026-12-24", sql=SQL_V1)["sql"]
