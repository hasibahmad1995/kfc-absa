from kfc_absa import rewrite_check as rc
from kfc_absa.decomposer import Part, Split


def test_prompt_names_restaurants_and_no_examples():
    s = rc.check_system(["Place A"])
    assert "Place A" in s and "{" not in s


def test_default_is_v3_and_older_are_kept():
    assert rc.check_system(["P"]) == rc.REWRITE_CHECK_SYSTEM_V3.format(restaurants="P")
    assert "other parts" in rc.check_system(["P"]) and "other parts" not in rc.check_system(["P"], rc.REWRITE_CHECK_SYSTEM)
    assert "translation" in rc.check_system(["P"], rc.REWRITE_CHECK_SYSTEM_V2)


def test_other_parts_in_message_only_when_given():
    assert "<other_parts>" not in rc.check_message("m", [], "Q?")             # v1/v2 keys unchanged
    assert "<other_parts>\n- A?\n- B?\n</other_parts>" in rc.check_message("m", [], "Q?", ["A?", "B?"])
    assert "<other_parts>\nnone\n</other_parts>" in rc.check_message("m", [], "Q?", [])
    split = Split("m", parts=[Part("q1", "a"), Part("q2", "b"), Part("q3", "c")])
    assert rc.others_of(split, 1) == ["q1", "q3"]


def test_flagged_needs_something_added():
    assert rc.flagged({"added": [], "ask_back": None}) is None
    assert rc.flagged(None) is None                       # a broken check never blocks a part
    assert rc.flagged({"added": ["a time"], "ask_back": "Which time?"}) == "Which time?"
    assert rc.flagged({"added": ["x"], "ask_back": None})  # a flag with no question still asks back


def test_apply_checks_sets_ask_back_only_on_flagged_parts():
    split = Split("m", parts=[Part("q1", "a"), Part("q2", "b"), Part("q3", "c", ask_back="own?")])
    out = rc.apply_checks(split, [{"added": ["x"], "ask_back": "What?"}, {"added": [], "ask_back": None},
                                  {"added": ["y"], "ask_back": "Other?"}])
    assert [p.ask_back for p in out.parts] == ["What?", None, "own?"]
    assert split.parts[0].ask_back is None                # the input is not changed


def test_message_has_tags():
    m = rc.check_message("hi", ["earlier q"], "Q?")
    assert "<message>\nhi\n</message>" in m and "- earlier q" in m and "<rewritten_part>\nQ?\n</rewritten_part>" in m


def test_v4_writes_why_first():
    assert list(rc.reply_schema(why=True)["schema"]["properties"])[0] == "why"
    assert "why" not in rc.reply_schema()["schema"]["properties"]
    assert 'First write in "why"' in rc.REWRITE_CHECK_SYSTEM_V4 and "other parts" in rc.REWRITE_CHECK_SYSTEM_V4


def test_majority_needs_more_than_half():
    a, n = {"added": ["x"], "ask_back": "What?"}, {"added": [], "ask_back": None}
    assert rc.flagged(rc.majority([a, a, n])) == "What?"
    assert rc.flagged(rc.majority([a, n, n])) is None
    assert rc.flagged(rc.majority([a, None, None])) is None


def test_vote_check_asks_back_on_the_majority(monkeypatch):
    calls = []
    answers = {"q1": [["x"], ["x"], []], "q2": [["y"], [], []]}

    def fake(model, message, history, question, system, others):
        calls.append((question, tuple(others)))
        added = answers[question].pop()
        return {"added": added, "ask_back": "What?" if added else None}, {}, []

    monkeypatch.setattr(rc, "ask_check", fake)
    split = Split("m", parts=[Part("q1", "a"), Part("q2", "b"), Part("q3", "c", ask_back="own?")])
    out = rc.vote_check(None, "sys")(split, "m", [])
    assert [p.ask_back for p in out.parts] == ["What?", None, "own?"]
    assert len(calls) == 6 and ("q1", ("q2", "q3")) in calls      # q3 asks back already: not checked


def test_vote_check_failure_flags_nothing(monkeypatch):
    def boom(*a):
        raise RuntimeError("down")
    monkeypatch.setattr(rc, "ask_check", boom)
    split = Split("m", parts=[Part("q1", "a")])
    assert rc.vote_check(None, "sys")(split, "m", []).parts[0].ask_back is None


# --- borders of the vote and the check

A, N = {"added": ["x"], "ask_back": "What?"}, {"added": [], "ask_back": None}


def test_majority_a_tie_is_not_flagged():
    assert rc.flagged(rc.majority([A, A, N, N])) is None          # exactly half: not more than half
    assert rc.flagged(rc.majority([A, A, A, N])) == "What?"        # just over half
    assert rc.flagged(rc.majority([A, N])) is None


def test_majority_of_one_and_of_none():
    assert rc.flagged(rc.majority([A])) == "What?"
    assert rc.flagged(rc.majority([N])) is None
    assert rc.flagged(rc.majority([])) is None                     # no runs: nothing flagged


def test_majority_keeps_the_first_flagged_question():
    b = {"added": ["y"], "ask_back": "Which?"}
    assert rc.flagged(rc.majority([N, b, A])) == "Which?"


def test_flagged_with_a_blank_question_back_still_asks():
    assert rc.flagged({"added": ["x"], "ask_back": "   "}) == "What exactly do you mean? Please say a bit more."
    assert rc.flagged({"added": [""], "ask_back": None})           # a non-empty list counts, even with an empty item
    assert rc.flagged({"ask_back": "x"}) is None                   # no "added" key: nothing added


def test_others_of_one_part_is_empty():
    assert rc.others_of(Split("m", parts=[Part("q", "a")]), 0) == []


def test_vote_check_with_no_parts_makes_no_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(rc, "ask_check", lambda *a: calls.append(a))
    split = Split("m", parts=[])
    assert rc.vote_check(None, "sys")(split, "m", []) is split and calls == []


def test_vote_check_with_one_vote_and_with_an_even_number(monkeypatch):
    replies = iter([A, A, N, N])
    monkeypatch.setattr(rc, "ask_check", lambda *a: (next(replies), {}, []))
    split = Split("m", parts=[Part("q", "a")])
    assert rc.vote_check(None, "sys", votes=4)(split, "m", []).parts[0].ask_back is None    # 2 of 4: a tie
    monkeypatch.setattr(rc, "ask_check", lambda *a: (A, {}, []))
    assert rc.vote_check(None, "sys", votes=1)(split, "m", []).parts[0].ask_back == "What?"


def test_vote_check_some_calls_fail(monkeypatch):
    replies = iter([A, A, RuntimeError("down")])

    def flaky(*a):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r, {}, []
    monkeypatch.setattr(rc, "ask_check", flaky)
    log = []
    out = rc.vote_check(None, "sys", log=log)(Split("m", parts=[Part("q", "a")]), "m", [])
    assert out.parts[0].ask_back == "What?" and any("the check failed" in p for e in log for p in e["problems"])
