import yaml

from kfc_absa import router_eval as re_


def test_the_writer_prompt_names_every_route_and_user_and_no_test_question():
    system = re_.ROUTE_WRITER_SYSTEM
    for route in re_.ROUTE_KINDS:
        assert f"- {route}:" in system
    for asker in re_.ASKERS:
        assert asker in system
    assert "possible customer" not in system and "8 questions: 3 numbers, 3 both, 1 opinions, 1 neither" in system
    old = [q["question"] for q in yaml.safe_load(open("data/labels/router_test_old.yaml", encoding="utf-8"))]
    assert not [q for q in old if q.lower() in system.lower()]


def test_the_reply_check_keeps_good_questions_and_reports_problems():
    reply = {"questions": [{"route": "numbers", "question": "how many 1 star reviews", "why": "a count"},
                           {"route": "Numbers", "question": "How many 1 star  reviews", "why": "repeat"},
                           {"route": "maybe", "question": "x", "why": ""},
                           {"route": "both", "question": "", "why": ""}]}
    out, problems = re_.check_route_questions(reply, "staff trainer")
    assert [q["question"] for q in out] == ["how many 1 star reviews"]
    assert any("repeat" in p for p in problems) and any("unknown route" in p for p in problems)
    assert any("no text" in p for p in problems) and any("route 'both'" in p for p in problems)


def test_the_old_marks_cover_113_questions_with_known_routes():
    old = yaml.safe_load(open("data/labels/router_test_old.yaml", encoding="utf-8"))
    assert len(old) == 113 and {q["checked_route"] for q in old} <= set(re_.ROUTE_KINDS)
    new = yaml.safe_load(open("data/labels/router_test_new.yaml", encoding="utf-8"))
    assert len(new) == 55 and {q["checked_route"] for q in new} <= set(re_.ROUTE_KINDS)


def test_the_route_check_is_blind_and_reads_numbered_replies():
    system = re_.ROUTE_CHECK_SYSTEM
    for route in re_.ROUTE_KINDS:
        assert f"- {route}:" in system
    assert "checked_route" not in system and "Claude" not in system
    assert re_.route_check_message(["a?", "b?"]) == "1. a?\n2. b?"
    got, problems = re_.check_route_check({"routes": [{"n": 1, "route": "Both", "why": "x"}, {"n": 3, "route": "both"},
                                                      {"n": 2, "route": "maybe"}]}, 2)
    assert got == {1: ("both", "x")} and any("bad entry" in p for p in problems) and any("[2]" in p for p in problems)


def test_marking_v2_never_asks_to_guess_what_the_reviews_hold():
    from kfc_absa import router_eval as rev
    assert "no customer review could hold" not in rev.ROUTE_CHECK_SYSTEM_V2
    assert "Never judge" in rev.ROUTE_CHECK_SYSTEM_V2 and "never neither" in rev.ROUTE_CHECK_SYSTEM_V2
    assert rev.ROUTE_CHECK_SYSTEM == rev._check_system()      # v1 unchanged for the saved run
    assert rev.CHECK_MODEL != rev.MARK_MODEL
