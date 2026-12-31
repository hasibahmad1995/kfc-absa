"""The whole flow, offline: the decomposer, the answer paths and the rewriter are fakes, so no model is called."""
from dataclasses import dataclass

from langgraph.types import Command

from kfc_absa.decomposer import EMPTY_ASK, Part, Split
from kfc_absa.flow import STILL_UNCLEAR, WAITS_FOR_ABOVE, build_flow, fill_in_code, join, model_decompose


@dataclass
class Answer:
    text: str


class Fakes:
    """splits: {message: Split}; every answered question and every rewrite is recorded."""

    def __init__(self, splits):
        self.splits, self.answered, self.rewrites, self.histories = splits, [], [], []

    def decompose(self, message, history):
        self.histories.append(list(history))
        return self.splits[message]

    def answer_one(self, question):
        self.answered.append(question)
        return Answer(f"answer to {question}")

    def rewrite(self, first, turns):
        self.rewrites.append((first, turns))
        return f"{first} -> {turns[-1]['reply']}"


def flow(fakes, **kw):
    return build_flow(fakes.decompose, fakes.answer_one, fill_in_code, fakes.rewrite, **kw)


def config(chat="1"):
    return {"configurable": {"thread_id": chat}}


def test_one_clear_question_gets_its_answer_alone():
    fakes = Fakes({"is the food good": Split("is the food good", parts=[Part("Is the food good?", "is the food good")])})
    out = flow(fakes).invoke({"message": "is the food good"}, config())
    assert out["reply"] == "answer to Is the food good?" and "__interrupt__" not in out


def test_several_parts_each_answer_under_its_question_and_a_needed_answer_is_filled_in():
    m = "which topic has most complaints and what do people say about it"
    fakes = Fakes({m: Split(m, parts=[Part("Which topic has the most complaints?", "which topic has most complaints"),
                                      Part("What do people say about that topic?", "what do people say about it", needs=1)])})
    out = flow(fakes).invoke({"message": m}, config())
    assert fakes.answered[0] == "Which topic has the most complaints?"
    assert fakes.answered[1].startswith("What do people say about that topic?\n(The answer to the earlier question")
    assert out["reply"].startswith("Which topic has the most complaints?\nanswer to Which topic")


def test_a_clear_part_runs_and_an_unclear_part_is_asked_back_then_answered_after_the_reply():
    m = "Is the chicken fresh? And how is it?"
    fakes = Fakes({m: Split(m, parts=[Part("Is the chicken fresh?", "Is the chicken fresh?"),
                                      Part("How is it?", "how is it", ask_back="What do you mean by 'it'?")]),
                   "how is it -> the service": Split("x", parts=[Part("How is the service?", "how is it -> the service")])})
    app = flow(fakes)
    out = app.invoke({"message": m}, config())
    shown = out["__interrupt__"][0].value["reply"]
    assert "answer to Is the chicken fresh?" in shown and "About \"how is it\":\nWhat do you mean by 'it'?" in shown
    assert fakes.answered == ["Is the chicken fresh?"]                       # the unclear part did not run
    out = app.invoke(Command(resume="the service"), config())
    assert fakes.rewrites == [("how is it", [{"asked": "What do you mean by 'it'?", "reply": "the service"}])]   # the user's own words
    assert out["reply"] == "answer to How is the service?" and fakes.answered[-1] == "How is the service?"


def test_after_max_asks_the_turn_ends_and_says_the_part_is_still_unclear():
    unclear = lambda text: Split(text, parts=[Part(text, text, ask_back="Which one?")])
    fakes = Fakes({"is it ok": unclear("is it ok"), "is it ok -> hmm": unclear("is it ok -> hmm"),
                   "is it ok -> hmm -> dunno": unclear("is it ok -> hmm -> dunno")})
    app = flow(fakes, max_asks=2)
    assert "__interrupt__" in app.invoke({"message": "is it ok"}, config())
    assert "__interrupt__" in app.invoke(Command(resume="hmm"), config())
    out = app.invoke(Command(resume="dunno"), config())
    assert "__interrupt__" not in out and STILL_UNCLEAR.format(n=2) in out["reply"] and fakes.answered == []


def test_a_question_back_about_the_whole_message_takes_the_reply_as_the_new_message_without_a_rewrite():
    fakes = Fakes({"hello!!": Split("hello!!", ask_back=EMPTY_ASK),
                   "is the food good": Split("is the food good", parts=[Part("Is the food good?", "is the food good")])})
    app = flow(fakes)
    out = app.invoke({"message": "hello!!"}, config())
    assert out["__interrupt__"][0].value["reply"] == EMPTY_ASK
    out = app.invoke(Command(resume="is the food good"), config())
    assert out["reply"] == "answer to Is the food good?" and fakes.rewrites == []


def test_the_next_message_gets_the_answered_questions_as_history_and_chats_are_kept_apart():
    fakes = Fakes({"service in 2023?": Split("service in 2023?", parts=[Part("What do people say about the service in 2023?", "service in 2023?")]),
                   "what about 2024?": Split("what about 2024?", parts=[Part("What do people say about the service in 2024?", "what about 2024?")])})
    app = flow(fakes)
    app.invoke({"message": "service in 2023?"}, config("a"))
    app.invoke({"message": "what about 2024?"}, config("a"))
    app.invoke({"message": "what about 2024?"}, config("b"))
    assert fakes.histories == [[], ["What do people say about the service in 2023?"], []]


def test_join_names_a_part_that_waits_for_an_unclear_part_and_the_parts_cut_off():
    from kfc_absa.decomposer import Done
    from kfc_absa.flow import entry
    split = Split("m", parts=[Part("Is it good?", "is it good", ask_back="What is 'it'?"), Part("Why?", "why", needs=1)],
                  not_answered=["q6"])                      # check_parts() keeps the cut questions as text
    done = [entry(Done(split.parts[0], "Is it good?", note="waits")), entry(Done(split.parts[1], "Why?", note="waits"))]
    text = join(split, done, asks=0)
    assert "What is 'it'?" in text and WAITS_FOR_ABOVE in text and 'Not answered (at most 5 questions per message): "q6"' in text


def test_model_decompose_uses_code_first_and_the_cache_key_holds_the_history(monkeypatch):
    from kfc_absa import flow as f
    calls = []
    monkeypatch.setattr(f, "ask_decomposer", lambda model, message, history, system: (
        calls.append(history) or ({"parts": [{"question": "Q?", "from_text": message, "needs": None, "ask_back": None}],
                                   "dropped": [], "ask_back": None}, {}, [])))

    class Cache:
        def __init__(self):
            self.keys = []

        def ask(self, key, make):
            self.keys.append(key)
            reply, problems = make(key)
            return reply, problems, False

    cache = Cache()
    decompose = model_decompose(None, "system", cache=cache)
    assert decompose("???", []).ask_back == EMPTY_ASK and calls == []           # code answers, no model call
    split = decompose("is the food good", ["earlier question"])
    assert split.parts[0].question == "Q?" and calls == [["earlier question"]] and "earlier question" in cache.keys[0]


def test_full_answers_with_tables_stay_out_of_the_saved_state_and_go_to_on_answer(monkeypatch):
    """The real answers hold tables (pandas), which the checkpointer cannot save; strict mode blocks any type not allowed."""
    import warnings

    import pandas as pd

    from kfc_absa.rag_answer import Answer as RagAnswer
    from kfc_absa.router import Routed
    from kfc_absa.text_to_sql import Result
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    table = pd.DataFrame({"opinion_id": [1], "opinion": ["good"]})
    full = lambda q: Routed(q, "both", "r", numbers=Result(q, rows=table), opinions=RagAnswer(q, "t", sources=table), text=f"answer to {q}")
    splits = {"m": Split("m", parts=[Part("A?", "a"), Part("B?", "b", ask_back="Which?")]),
              "b -> y": Split("b -> y", parts=[Part("B y?", "b -> y")])}
    got = []
    app = build_flow(lambda m, h: splits[m], full, fill_in_code, lambda f, t: f"{f} -> {t[-1]['reply']}", on_answer=got.append)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        app.invoke({"message": "m"}, config())
        out = app.invoke(Command(resume="y"), config())
    assert out["reply"] == "answer to B y?" and [d.question for d in got] == ["A?", "B y?"]
    assert got[0].result.opinions.sources.equals(table)


def test_model_decompose_runs_the_check_on_the_model_split(monkeypatch):
    import kfc_absa.flow as fl
    from kfc_absa.decomposer import Part, Split
    monkeypatch.setattr(fl, "before_model", lambda m: None)
    monkeypatch.setattr(fl, "ask_decomposer", lambda *a, **k: ({"r": 1}, {}, []))
    monkeypatch.setattr(fl, "check_parts", lambda reply, m: Split(m, parts=[Part("Q?", m)]))
    seen = []

    def check(split, message, history):
        seen.append((message, history))
        return Split(message, parts=[Part("Q?", message, ask_back="Which?")])

    out = model_decompose(None, "system", check=check)("hi", ["earlier"])
    assert seen == [("hi", ["earlier"])] and out.parts[0].ask_back == "Which?"


# --- regression tests for the PR #11 review, and their borders

def test_a_message_with_more_than_max_parts_names_the_cut_ones_without_crashing():
    from kfc_absa.decomposer import MAX_PARTS, check_parts
    asked = [f"Q{n}?" for n in range(1, MAX_PARTS + 3)]                 # 2 over the limit
    reply = {"parts": [{"question": q, "from_text": q, "needs": None, "ask_back": None} for q in asked], "dropped": []}
    split = check_parts(reply, " ".join(asked))
    fakes = Fakes({"m": split})
    out = flow(fakes).invoke({"message": "m"}, config())
    assert f'"Q{MAX_PARTS + 1}?"; "Q{MAX_PARTS + 2}?"' in out["reply"] and len(fakes.answered) == MAX_PARTS


def test_exactly_max_parts_cuts_nothing():
    from kfc_absa.decomposer import MAX_PARTS, check_parts
    asked = [f"Q{n}?" for n in range(1, MAX_PARTS + 1)]
    reply = {"parts": [{"question": q, "from_text": q, "needs": None, "ask_back": None} for q in asked], "dropped": []}
    out = flow(Fakes({"m": check_parts(reply, " ".join(asked))})).invoke({"message": "m"}, config())
    assert "Not answered" not in out["reply"]


def test_heading_and_history_keep_the_part_question_not_the_filled_in_answer():
    m = "which topic has most complaints and what do people say about it"
    fakes = Fakes({m: Split(m, parts=[Part("Which topic has the most complaints?", "which topic"),
                                      Part("What do people say about that topic?", "what about it", needs=1)]),
                   "next": Split("next", parts=[Part("Next?", "next")])})
    app = flow(fakes)
    out = app.invoke({"message": m}, config())
    assert "What do people say about that topic?\nanswer to" in out["reply"]
    assert "(The answer to the earlier question" not in out["reply"].split("\n")[3]     # the heading line of part 2
    app.invoke({"message": "next"}, config())
    assert fakes.histories[-1] == ["Which topic has the most complaints?", "What do people say about that topic?"]


def test_a_part_whose_needed_part_has_no_answer_says_so_and_does_not_wait():
    class Empty(Fakes):
        def answer_one(self, question):
            self.answered.append(question)
            return Answer("")
    m = "a and b"
    fakes = Empty({m: Split(m, parts=[Part("A?", "a"), Part("B?", "b", needs=1)])})
    out = flow(fakes).invoke({"message": m}, config())
    from kfc_absa.flow import NEEDS_MISSING
    assert "__interrupt__" not in out and NEEDS_MISSING in out["reply"] and WAITS_FOR_ABOVE not in out["reply"]


def test_after_max_asks_a_part_that_needs_the_unclear_part_says_it_is_not_answered():
    from kfc_absa.decomposer import Done
    from kfc_absa.flow import STILL_WAITING, entry
    split = Split("m", parts=[Part("Is it good?", "is it good", ask_back="What is 'it'?"), Part("Why?", "why", needs=1)])
    done = [entry(Done(split.parts[0], "Is it good?", note="waits: it is unclear; the user is asked")),
            entry(Done(split.parts[1], "Why?", note="waits: it needs part 1, which waits for the user"))]
    text = join(split, done, asks=2, max_asks=2)
    assert STILL_WAITING in text and "waits:" not in text


def test_rewrite_from_question_keeps_the_old_behaviour_for_saved_runs():
    m = "how is it"
    fakes = Fakes({m: Split(m, parts=[Part("How is it?", "how is it", ask_back="What is 'it'?")]),
                   "How is it? -> food": Split("x", parts=[Part("How is the food?", "food")])})
    app = flow(fakes, rewrite_from="question")
    app.invoke({"message": m}, config())
    app.invoke(Command(resume="food"), config())
    assert fakes.rewrites[0][0] == "How is it?"
