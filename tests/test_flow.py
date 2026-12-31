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
                   "How is it? -> the service": Split("x", parts=[Part("How is the service?", "How is it? -> the service")])})
    app = flow(fakes)
    out = app.invoke({"message": m}, config())
    shown = out["__interrupt__"][0].value["reply"]
    assert "answer to Is the chicken fresh?" in shown and "About \"how is it\":\nWhat do you mean by 'it'?" in shown
    assert fakes.answered == ["Is the chicken fresh?"]                       # the unclear part did not run
    out = app.invoke(Command(resume="the service"), config())
    assert fakes.rewrites == [("How is it?", [{"asked": "What do you mean by 'it'?", "reply": "the service"}])]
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
                  not_answered=[Part("Q6?", "q6")])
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
              "B? -> y": Split("B? -> y", parts=[Part("B y?", "B? -> y")])}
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
