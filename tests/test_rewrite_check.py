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
