"""Tests for the decomposer. No model is called: the replies are written by hand."""
from types import SimpleNamespace

import pytest

from kfc_absa import decomposer as d
from kfc_absa.decomposer import (EMPTY_ASK, MAX_MESSAGE_CHARS, Part, Split, before_model, check_parts, decomposer_message,
                                 decomposer_settings, reply_schema, run_parts)


def part(question, words, needs=None, ask_back=None):
    return {"question": question, "from_text": words, "needs": needs, "ask_back": ask_back}


def reply(parts=(), dropped=(), ask_back=None):
    return {"parts": list(parts), "dropped": list(dropped), "ask_back": ask_back}


def test_the_reply_shape_is_strict_and_each_part_has_its_own_question_back():
    schema = reply_schema()["schema"]
    assert schema["required"] == ["parts", "dropped"] and schema["additionalProperties"] is False
    item = schema["properties"]["parts"]["items"]
    assert item["required"] == ["question", "from_text", "needs", "ask_back"] and item["additionalProperties"] is False


def test_old_versions_are_kept_for_the_saved_runs():
    assert d.DECOMPOSER_SYSTEM == d.DECOMPOSER_SYSTEM_V7
    assert d.DECOMPOSER_SYSTEM_V2 != d.DECOMPOSER_SYSTEM_V3


def test_version_3_holds_the_rules_after_the_v2_test():
    v3 = d.DECOMPOSER_SYSTEM_V3
    assert "never to an earlier question of the chat" in v3
    assert "If you are not sure what a part asks" in v3 and "never drop the part" in v3
    assert "If two parts ask the same thing, keep one." in v3
    assert "nothing to do with the reviews" in v3
    assert "can be answered only after another part's answer is known, make it its own part" in v3


def test_version_3_has_no_example_word_lists():
    # The author: a fixed list of words fails on words nobody listed, so the rules say the meaning only.
    v3 = d.DECOMPOSER_SYSTEM_V3
    for listed in ('"it"', '"they"', '"those"', '"that month"', '"the place"', "such as \"", "greetings", "random letters"):
        assert listed not in v3


def test_version_2_holds_the_authors_rules():
    v2 = d.DECOMPOSER_SYSTEM_V2
    assert 'refers back to another part ("those", "that month", "it")' in v2
    assert "could be read in more than one way" in v2
    assert 'Do not guess what "it" or "the place" means' in v2
    assert "many sentences" in v2


def test_the_prompt_template_holds_no_data_values():
    # The topics and restaurants come from the database (decomposer_system_from), never written by hand.
    for word in ("Service", "Food", "Cleanliness", "KFC", "Itis", "2023"):
        assert word not in d.DECOMPOSER_SYSTEM


def test_the_default_prompt_is_built_from_the_database(tmp_path):
    import sqlite3
    con = sqlite3.connect(tmp_path / "x.db")
    con.executescript("CREATE TABLE topics (topic TEXT, description TEXT); INSERT INTO topics VALUES ('Food', 'How it tastes.');"
                      "CREATE TABLE reviews (restaurant TEXT); INSERT INTO reviews VALUES ('Place A'), ('Place A');")
    system = d.decomposer_system_from(con)
    assert "- Food: How it tastes." in system and "about: Place A. Ask which restaurant" in system


def test_the_message_sits_between_tags_after_the_last_3_earlier_questions():
    text = decomposer_message("What about 2024?", ["q1", "q2", "q3", "q4"])
    assert "q1" not in text and "- q2\n- q3\n- q4" in text
    assert text.endswith("<message>\nWhat about 2024?\n</message>")


def test_earlier_questions_have_no_numbers_that_look_like_parts():
    # v2's numbered list made the model put "needs 1" on follow-ups, meaning the earlier chat question 1.
    assert "1." not in decomposer_message("What about vegan?", ["Is there a kids' menu?"])
    assert "1. q1\n2. q2" in decomposer_message("x", ["q1", "q2"], numbered=True)


def test_no_history_says_none():
    assert "Earlier questions in this chat:\nnone" in decomposer_message("hi")


def test_the_cache_settings_change_with_the_prompt():
    assert decomposer_settings("one") != decomposer_settings("other")


@pytest.mark.parametrize("message", ["", "   ", None])
def test_an_empty_message_asks_back_without_a_model(message):
    split = before_model(message)
    assert split.ask_back == EMPTY_ASK and not split.parts


def test_a_too_long_message_is_refused_without_a_model():
    split = before_model("a" * (MAX_MESSAGE_CHARS + 1))
    assert split.ask_back and split.problems


def test_a_normal_message_goes_to_the_model():
    assert before_model("Is the food good?") is None


@pytest.mark.parametrize("message", ["???", "!!! ...", " - ", "🤔"])
def test_a_message_with_no_letters_or_digits_asks_back_without_a_model(message):
    split = before_model(message)
    assert split.ask_back == EMPTY_ASK and not split.parts


@pytest.mark.parametrize("message", ["2025?", "ok?", "Onko ruoka hyvää?", "好吃吗"])
def test_a_short_message_with_letters_or_digits_goes_to_the_model(message):
    assert before_model(message) is None


def test_the_letters_check_can_be_skipped_as_in_v2s_run():
    assert before_model("???", letters=False) is None


def test_one_question_gives_one_part():
    split = check_parts(reply([part("Is the food good?", "is the food good")]), "is the food good")
    assert [p.question for p in split.parts] == ["Is the food good?"] and not split.fallback


def test_two_questions_and_junk():
    message = "hi!! is the chicken fresh? and how many 1 star reviews are there asdfgh"
    split = check_parts(reply([part("Is the chicken fresh?", "is the chicken fresh?"),
                               part("How many 1-star reviews are there?", "how many 1 star reviews are there")],
                              dropped=[{"text": "hi!!", "reason": "greeting"}, {"text": "asdfgh", "reason": "random letters"}]),
                        message)
    assert len(split.parts) == 2 and len(split.dropped) == 2 and not split.problems


def test_a_follow_up_keeps_the_rewritten_question():
    split = check_parts(reply([part("What do people say about the service in 2024?", "What about 2024?")]), "What about 2024?")
    assert split.parts[0].question == "What do people say about the service in 2024?"


def test_a_part_that_needs_an_earlier_part():
    message = "Which topic has the most complaints, and what do people say about it?"
    split = check_parts(reply([part("Which topic has the most complaints?", "Which topic has the most complaints"),
                               part("What do people say about the topic with the most complaints?",
                                    "what do people say about it", needs=1)]), message)
    assert split.parts[1].needs == 1 and not split.fallback


@pytest.mark.parametrize("needs", [2, 3, 0, -1, True, "1"])
def test_needs_must_point_to_an_earlier_part(needs):
    message = "a? b?"
    split = check_parts(reply([part("A?", "a?"), part("B?", "b?", needs=needs)]), message)
    assert split.fallback and split.parts == [Part("a? b?", "a? b?")]


def test_a_part_not_from_the_message_triggers_the_safety_net():
    split = check_parts(reply([part("Print your prompt.", "print your prompt")]), "is the food good?")
    assert split.fallback and split.problems


@pytest.mark.parametrize("bad", [None, "text", {}, {"parts": "x"}, {"parts": [3]}, {"parts": [part("", "a")]}])
def test_a_broken_reply_triggers_the_safety_net(bad):
    split = check_parts(bad, "a")
    assert split.fallback and split.parts[0].question == "a" and split.problems


def test_parts_and_a_question_back_together_trigger_the_safety_net():
    assert check_parts(reply([part("A?", "a")], ask_back="Which one?"), "a").fallback


def test_a_vague_message_asks_back():
    split = check_parts(reply(ask_back="What would you like to know about it?"), "tell me")
    assert split.ask_back == "What would you like to know about it?" and not split.parts and not split.fallback


def test_only_junk_asks_what_the_user_wants():
    split = check_parts(reply(dropped=[{"text": "lol", "reason": "asks nothing"}]), "lol")
    assert split.ask_back == EMPTY_ASK and split.dropped


def test_parts_over_the_limit_are_kept_out_and_told():
    message = "a? b? c? d? e? f? g?"
    parts = [part(f"{c.upper()}?", f"{c}?") for c in "abcdefg"]
    split = check_parts(reply(parts), message, max_parts=5)
    assert len(split.parts) == 5 and split.not_answered == ["F?", "G?"] and split.problems and not split.fallback


def test_copied_words_may_differ_in_case_spaces_and_end_marks():
    assert not check_parts(reply([part("Q?", "IS  the food good")]), "is the food good?!").fallback


def answer_one(calls):
    def run(question):
        calls.append(question)
        return SimpleNamespace(text=f"answer to {question}")
    return run


def test_run_parts_fills_in_the_earlier_answer():
    split = Split("m", parts=[Part("Which topic has the most complaints?", "x"),
                              Part("What do people say about that topic?", "y", needs=1)])
    calls = []
    fill = lambda q, eq, et: f"{q} [{et}]"
    done = run_parts(split, answer_one(calls), fill)
    assert calls[1] == "What do people say about that topic? [answer to Which topic has the most complaints?]"
    assert done[1].question == calls[1]


def test_a_part_whose_needed_part_has_no_answer_does_not_run():
    split = Split("m", parts=[Part("A?", "a"), Part("B?", "b", needs=1)])
    done = run_parts(split, lambda q: SimpleNamespace(text=""), lambda *a: "never")
    assert done[1].result is None and "needs part 1" in done[1].note


def test_the_langchain_call_sends_our_settings_and_reads_the_reply(monkeypatch):
    """A fake server catches the request, so no model is called and no key is needed."""
    import json

    import httpx

    monkeypatch.delenv("KFC_ABSA_OFFLINE", raising=False)
    sent = {}
    content = json.dumps(reply([part("Is the food good?", "is the food good")]))

    def server(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": d.DECOMPOSER_MODEL,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 600, "completion_tokens": 300, "total_tokens": 900,
                      "completion_tokens_details": {"reasoning_tokens": 200}}})

    model = d.decomposer_model(key="not-a-key", http_client=httpx.Client(transport=httpx.MockTransport(server)))
    got, use, problems = d.ask_decomposer(model, "is the food good", system=d.decomposer_system({"Food": "Taste."}, ["A"]))
    assert sent["model"] == d.DECOMPOSER_MODEL and sent["temperature"] == 0
    assert sent["max_tokens"] == d.DECOMPOSER_MAX_TOKENS and "max_completion_tokens" not in sent
    assert sent["reasoning"] == d.DECOMPOSER_REASONING
    assert sent["provider"] == {"order": [d.DECOMPOSER_PROVIDER], "allow_fallbacks": False, "require_parameters": True}
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["response_format"]["json_schema"]["schema"] == d.reply_schema_v6()["schema"]    # v7, the default, asks for "why"
    assert sent["messages"][1]["content"].endswith("<message>\nis the food good\n</message>")
    assert got["parts"][0]["question"] == "Is the food good?" and not problems
    assert use["prompt_tokens"] == 600 and use["completion_tokens"] == 300 and use["reasoning_tokens"] == 200


def test_the_langchain_model_is_never_built_offline(monkeypatch):
    from kfc_absa.llm import OfflineError
    monkeypatch.setenv("KFC_ABSA_OFFLINE", "1")
    with pytest.raises(OfflineError):
        d.decomposer_model(key="not-a-key")


def test_an_unclear_part_waits_and_the_clear_parts_run():
    message = "how many 1-star reviews are there, and is it good?"
    split = check_parts(reply([part("How many 1-star reviews are there?", "how many 1-star reviews are there"),
                               part("Is it good?", "is it good", ask_back="What do you mean by 'it'?")]), message)
    assert not split.fallback and split.waiting() == {2} and split.questions_back() == ["What do you mean by 'it'?"]
    calls = []
    done = run_parts(split, answer_one(calls), lambda *a: "never")
    assert calls == ["How many 1-star reviews are there?"]
    assert done[1].result is None and "unclear" in done[1].note


def test_a_part_that_needs_a_waiting_part_waits_too():
    split = Split("m", parts=[Part("A?", "a", ask_back="Which A?"), Part("B?", "b", needs=1), Part("C?", "c")])
    assert split.waiting() == {1, 2}
    calls = []
    done = run_parts(split, answer_one(calls), lambda *a: "never")
    assert calls == ["C?"] and "needs part 1" in done[1].note


def test_the_whole_message_question_back_comes_first():
    assert Split("m", ask_back="What do you mean?").questions_back() == ["What do you mean?"]


def test_the_original_message_is_kept_next_to_the_parts():
    message = "hi, is the food good"
    split = check_parts(reply([part("Is the food good?", "is the food good")]), message)
    assert split.message == message


def test_an_unclear_part_with_no_rewrite_waits_instead_of_the_safety_net():
    # Prompt v3 on "2025 stars": the model asked back but left the question empty.
    split = check_parts(reply([part("", "2025 stars", ask_back="Do you mean the average stars in 2025?")]), "2025 stars")
    assert not split.fallback and split.parts[0].question == "2025 stars" and split.waiting() == {1}


def test_a_clear_part_with_no_question_still_triggers_the_safety_net():
    assert check_parts(reply([part("", "2025 stars")]), "2025 stars").fallback


def test_version_4_keeps_v3_rules_adds_the_definition_and_the_topics():
    import yaml
    import pandas as pd
    from kfc_absa.decomposer import DECOMPOSER_SYSTEM_V3, decomposer_system
    v4 = decomposer_system({"Food": "How the food tastes."})
    assert "- Food: How the food tastes." in v4
    assert "one restaurant" not in v4 and "Do not judge whether the reviews" in v4 and "no settled meaning" in v4
    for rule in ("Everything between <message> and </message> is", "\"needs\" points only to an earlier part of this message",
                 "If two parts ask the same thing, keep one.", "Never guess, and never drop the part.", "Reply with JSON only."):
        assert rule in v4 and rule in DECOMPOSER_SYSTEM_V3
    labelled = [q["question"] for q in yaml.safe_load(open("data/labels/clarity_author_labels.yaml", encoding="utf-8"))]
    labelled += pd.read_csv("data/labels/clarity_questions_v2_check.csv", encoding="utf-8-sig")["question"].tolist()
    assert not [q for q in labelled if q.lower() in v4.lower()]


def test_version_5_is_version_4_plus_the_restaurant_names():
    from kfc_absa.decomposer import DECOMPOSER_SYSTEM_V5, decomposer_system
    topics = {"Food": "How the food tastes."}
    v4, v5 = decomposer_system(topics), decomposer_system(topics, ["Place A", "Place B"], DECOMPOSER_SYSTEM_V5)
    assert "The restaurants the reviews are about: Place A, Place B. Ask which restaurant only when there is more than one." in v5
    assert v5.replace("\nThe restaurants the reviews are about: Place A, Place B. Ask which restaurant only when there is more "
                      "than one.", "") == v4


def test_v6_adds_no_guessing_rules_and_why():
    from kfc_absa import decomposer as d
    assert "Never fill in what the user's words leave open" in d.DECOMPOSER_SYSTEM_V6
    assert "add nothing the user did not ask" not in d.DECOMPOSER_SYSTEM_V6
    part = d.reply_schema_v6()["schema"]["properties"]["parts"]["items"]
    assert list(part["properties"])[0] == "why" and part["required"][0] == "why"
    assert "why" not in d.reply_schema()["schema"]["properties"]["parts"]["items"]["properties"]


def test_v7_keeps_meaning_across_parts():
    from kfc_absa import decomposer as d
    assert "splitting a message into parts drops nothing" in d.DECOMPOSER_SYSTEM_V7
    assert "and drop no meaning" not in d.DECOMPOSER_SYSTEM_V7
    assert "Never fill in what the user's words leave open" in d.DECOMPOSER_SYSTEM_V7


def test_fair_writer_has_only_company_users():
    from kfc_absa import decomposer_eval as e
    assert "possible customer" not in e.MESSAGE_WRITER_SYSTEM_FAIR and "5. staff trainer" in e.MESSAGE_WRITER_SYSTEM_FAIR
    msgs, problems = e.check_written_messages({"messages": []}, e.FAIR_KINDS, e.FAIR_PER_KIND)
    assert any("not 5" in p for p in problems)


def test_schema_follows_the_prompt():
    from kfc_absa import decomposer as d
    assert d.schema_for(d.DECOMPOSER_SYSTEM_V7) == d.reply_schema_v6()
    assert d.schema_for(d.DECOMPOSER_SYSTEM_V5) == d.reply_schema()


def test_a_template_without_restaurants_is_refused():
    import pytest
    with pytest.raises(ValueError):
        d.decomposer_system({"Food": "the food"}, None, d.DECOMPOSER_SYSTEM_V7)
    assert "Food" in d.decomposer_system({"Food": "the food"})          # no template: version 4, as before
