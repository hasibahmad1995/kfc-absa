"""Tests for the ask-back loop and its test helpers. No model and no search run: both are made-up functions."""
import pytest

from functools import partial

from kfc_absa.ask_back import (ASK_BACK_SYSTEM, ASK_BACK_SYSTEM_V2, ASK_BACK_SYSTEM_V3, FALLBACK_QUESTION_BACK, MAX_ASKS, REWRITE_SYSTEM,
                               ask_back_message, ask_back_message_v3, ask_back_schema, build_loop, found_topics,
                               model_question_writer, rewrite_message, rewrite_schema)
from kfc_absa.ask_back_eval import (PER_KIND, SCENARIO_KINDS, SCENARIO_WRITER_SYSTEM, USER_SYSTEM, NotSaved, check_scenarios,
                                    loop_record, run_scenario, saved_step, user_message)
from kfc_absa.llm import SavedAnswers

TOPICS = {1: {"Food"}, 2: {"Food", "Price"}, 3: {"Service"}}


def fake_search(scores):
    """search(question) -> found, with the best score looked up by the question."""
    return lambda question: [(1, scores.get(question, 0.0)), (2, 0.0), (3, 0.0)]


def recorder():
    calls = {"write_back": 0, "rewrite": 0}

    def write_back(first, question, turns, topics):
        calls["write_back"] += 1
        return f"back {len(turns) + 1}"

    def rewrite(first, turns):
        calls["rewrite"] += 1
        return " + ".join([first] + [t["reply"] for t in turns])
    return calls, write_back, rewrite


def run(scores, replies, threshold=0.5, max_asks=MAX_ASKS):
    calls, write_back, rewrite = recorder()
    app = build_loop(fake_search(scores), write_back, rewrite, threshold, TOPICS, max_asks=max_asks)
    answers = iter(replies)
    state = run_scenario(app, {"first_message": "q"}, lambda turns, asked: next(answers), "t1")
    return state, calls


def test_a_high_score_answers_without_asking():
    state, calls = run({"q": 0.9}, [])
    assert state["outcome"] == "answer" and not state.get("turns") and calls == {"write_back": 0, "rewrite": 0}


def test_a_low_score_asks_back_and_the_reply_leads_to_an_answer():
    state, calls = run({"q + music": 0.8}, ["music"])
    assert state["outcome"] == "answer"
    assert [t["reply"] for t in state["turns"]] == ["music"]
    assert [r["question"] for r in state["rounds"]] == ["q", "q + music"]


def test_two_questions_back_then_an_answer():
    state, _ = run({"q + a + b": 0.8}, ["a", "b"])
    assert state["outcome"] == "answer" and len(state["turns"]) == 2


def test_it_stops_after_max_asks_with_not_covered():
    state, _ = run({}, ["a", "b", "never asked"])
    assert state["outcome"] == "not covered" and len(state["turns"]) == MAX_ASKS
    assert len(state["rounds"]) == MAX_ASKS + 1


def test_the_model_writes_each_question_back_once_even_after_the_pause():
    # LangGraph runs a paused step again from its start on resume; the model call is in its own step, so it runs once per ask.
    _, calls = run({}, ["a", "b"])
    assert calls == {"write_back": MAX_ASKS, "rewrite": MAX_ASKS}


def test_the_threshold_counts_as_found():
    state, _ = run({"q": 0.5}, [], threshold=0.5)
    assert state["outcome"] == "answer"


def test_an_empty_search_is_a_low_score():
    calls, write_back, rewrite = recorder()
    app = build_loop(lambda q: [], write_back, rewrite, 0.5, TOPICS, max_asks=0)
    state = run_scenario(app, {"first_message": "q"}, lambda turns, asked: "x", "t2")
    assert state["outcome"] == "not covered" and state["rounds"][0]["best"] == 0.0


def test_separate_chats_do_not_mix():
    calls, write_back, rewrite = recorder()
    app = build_loop(fake_search({"q + a": 0.9}), write_back, rewrite, 0.5, TOPICS)
    one = run_scenario(app, {"first_message": "q"}, lambda turns, asked: "a", "chat 1")
    two = run_scenario(app, {"first_message": "other"}, lambda turns, asked: "z", "chat 2")
    assert one["outcome"] == "answer" and two["first"] == "other" and all(t["reply"] == "z" for t in two["turns"])


def test_found_topics_counts_the_best_ten_most_first():
    assert found_topics([(1, .9), (2, .8), (3, .1)], TOPICS) == [("Food", 2), ("Price", 1), ("Service", 1)]
    assert found_topics([(3, .9)] * 12, TOPICS) == [("Service", 10)]


def test_the_messages_hold_the_talk_and_the_topics():
    turns = [{"asked": "Which part?", "reply": "the music"}]
    text = ask_back_message("How's the vibe?", "How's the vibe?", turns, [("Atmosphere", 3)])
    assert "How's the vibe?" in text and "Which part?" in text and "the music" in text and "Atmosphere (3)" in text
    assert "none" in ask_back_message("q", "q", [], [])
    assert "the music" in rewrite_message("How's the vibe?", turns)


def test_the_schemas_are_strict():
    for schema in (ask_back_schema(), rewrite_schema()):
        assert schema["strict"] and schema["schema"]["additionalProperties"] is False


def test_the_prompts_hold_no_data_values_or_word_lists():
    for prompt in (ASK_BACK_SYSTEM, REWRITE_SYSTEM):
        for word in ("Food", "Service", "KFC", "Itis", "2025", '"it"'):
            assert word not in prompt


def test_the_fallback_question_is_a_question():
    assert FALLBACK_QUESTION_BACK.endswith("?")


def scenario(kind, first, end="answer"):
    return {"kind": kind, "asker": "possible customer", "goal": "g", "first_message": first, "behaviour": "short",
            "expected_question": "q", "expected_end": end}


def test_check_scenarios_keeps_good_ones_and_reports_problems():
    good = [scenario(k, f"{k} {i}") for k in SCENARIO_KINDS for i in range(PER_KIND)]
    out, problems = check_scenarios({"scenarios": good})
    assert len(out) == len(good) and not problems
    bad = good[:-1] + [scenario("nonsense", "x"), scenario(list(SCENARIO_KINDS)[0], good[0]["first_message"].upper()),
                       scenario(list(SCENARIO_KINDS)[1], "new", end="maybe")]
    out, problems = check_scenarios({"scenarios": bad})
    assert any("unknown kind" in p for p in problems) and any("repeat" in p for p in problems)
    assert any("expected_end" in p for p in problems) and any("not 4" in p for p in problems)


@pytest.mark.parametrize("reply", [None, {}, {"scenarios": "x"}])
def test_check_scenarios_handles_a_broken_reply(reply):
    assert check_scenarios(reply) == ([], ["no usable list of scenarios from the model"])


def test_the_brief_names_every_kind_and_no_real_review():
    for kind in SCENARIO_KINDS:
        assert kind in SCENARIO_WRITER_SYSTEM
    assert "at most twice" in SCENARIO_WRITER_SYSTEM and "Who uses the assistant" in SCENARIO_WRITER_SYSTEM


def test_the_simulated_user_sees_the_talk_and_the_new_question():
    text = user_message("vibe?", [{"asked": "Which part?", "reply": "music"}], "Do you mean the volume?")
    assert text == "You: vibe?\nAssistant: Which part?\nYou: music\nAssistant: Do you mean the volume?"
    assert "{goal}" in USER_SYSTEM and "{behaviour}" in USER_SYSTEM


def test_saved_step_calls_once_then_replays(tmp_path):
    saved, log, calls = SavedAnswers(tmp_path / "s.json"), [], []

    def step(first, turns):
        calls.append(first)
        log.append({"use": {"completion_tokens": 3}, "problems": []})
        return first.upper()
    wrapped = saved_step(saved, "rewrite", step, log, run=True)
    assert wrapped("abc", []) == "ABC" and wrapped("abc", []) == "ABC"
    assert calls == ["abc"]
    again = saved_step(SavedAnswers(tmp_path / "s.json"), "rewrite", step, log, run=False)
    assert again("abc", []) == "ABC"                       # read back from the file, no call
    with pytest.raises(NotSaved):
        again("other", [])                                 # not saved and not allowed to call


def test_saved_step_keys_differ_by_name_and_inputs(tmp_path):
    saved, log = SavedAnswers(tmp_path / "s.json"), []
    saved_step(saved, "a", lambda x: x, log, run=True)("1")
    saved_step(saved, "b", lambda x: x, log, run=True)("1")
    saved_step(saved, "a", lambda x: x, log, run=True)("2")
    assert len(saved) == 3


def test_loop_record_compares_the_end_with_the_expected_end():
    state, _ = run({"q": 0.0, "q + more": 0.9}, ["more"])
    row = loop_record({"kind": "k", "first_message": "q", "expected_end": "answer", "expected_question": "q more"}, state)
    assert row["questions back"] == 1 and row["end"] == "answer" and row["end as expected"]
    assert row["best score per search"] == [0.0, 0.9] and row["last question searched"] == "q + more"
    stopped, _ = run({}, ["x", "y"])
    assert loop_record({"kind": "k", "first_message": "q", "expected_end": "no answer"}, stopped)["end as expected"]
    assert not loop_record({"kind": "k", "first_message": "q", "expected_end": "answer"}, stopped)["end as expected"]


def test_version_2_of_the_question_back_prompt_gives_the_unclear_question_as_the_reason():
    assert "not clear" in ASK_BACK_SYSTEM_V2 and "found little" not in ASK_BACK_SYSTEM_V2
    assert ASK_BACK_SYSTEM_V2.split("\n- ", 1)[1] == ASK_BACK_SYSTEM.split("\n- ", 1)[1].replace(
        "the reviews the search found", "the reviews the search found for the question")


def test_version_3_message_lists_the_restaurants_and_topic_names_without_counts():
    msg = ask_back_message_v3("is it good", "is it good", [], [("Food", 7), ("Service", 2)], ["Place A"])
    assert "Restaurants the reviews are about: Place A" in msg
    assert "most common first: Food, Service" in msg and "7" not in msg
    assert ask_back_message_v3("q", "q", [], [], ["A", "B"]).endswith("most common first: none")
    assert "Restaurants the reviews are about: A, B" in ask_back_message_v3("q", "q", [], [], ["A", "B"])


def test_version_3_prompt_has_the_four_fixes_and_keeps_the_rest_of_version_2():
    for rule in ("Ask which one only when there is more than one", "ask what it is. Do not guess",
                 "Every choice must be narrower than the question", "most common first"):
        assert rule in ASK_BACK_SYSTEM_V3
    for kept in ("The user's question is not clear", "Build on the user's words", "Ask about one thing only. Do not answer the question.",
                 "Reply with JSON only."):
        assert kept in ASK_BACK_SYSTEM_V3


class FakeModel:
    """Stands in for a LangChain chat model: keeps the messages it gets and replies with a fixed question back."""
    def __init__(self):
        self.seen = []

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        return {"parsed": {"question_back": " Which dish? "}, "raw": None}


def test_question_writer_sends_the_message_it_is_given():
    model, log = FakeModel(), []
    write_back = model_question_writer(model, log, ASK_BACK_SYSTEM_V3, partial(ask_back_message_v3, restaurants=["Place A"]))
    assert write_back("q", "q", [], [("Food", 3)]) == "Which dish?"
    assert model.seen[0][0] == ("system", ASK_BACK_SYSTEM_V3)
    assert model.seen[0][1] == ("user", ask_back_message_v3("q", "q", [], [("Food", 3)], ["Place A"]))
    assert log[0]["problems"] == []
    model_question_writer(model, [], None)("q", "q", [], [("Food", 3)])
    assert model.seen[1] == [("system", ASK_BACK_SYSTEM), ("user", ask_back_message("q", "q", [], [("Food", 3)]))]


class NullModel(FakeModel):
    """A provider that breaks the schema: the field is there but null."""
    def __init__(self, reply):
        super().__init__()
        self.reply = reply

    def invoke(self, messages):
        self.seen.append(messages)
        return {"parsed": self.reply, "raw": None}


def test_a_null_or_missing_field_falls_back_instead_of_crashing():
    from kfc_absa.ask_back import FALLBACK_QUESTION_BACK, model_rewriter
    for reply in ({"question_back": None}, {}, None, {"question_back": "   "}, {"question_back": 3}):
        text = model_question_writer(NullModel(reply), [], None)("q", "q", [], [])
        assert text == (FALLBACK_QUESTION_BACK if reply != {"question_back": 3} else "3")
    for reply in ({"question": None}, {}, None, {"question": ""}):
        assert model_rewriter(NullModel(reply))("is it ok", [{"asked": "Which?", "reply": "food"}]) == "is it ok (food)"
