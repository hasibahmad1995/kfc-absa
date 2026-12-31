"""The whole question flow: one chat turn, from the user's message to one reply. Wired with LangGraph.

The question path is the author's design: the decomposer splits the message and asks back about unclear parts (never guess); each
clear part goes to the router, which runs the numbers path, the opinions path, both or neither; the user gets one reply. LangGraph
wires the flow (the author's choice of tools, 2026-12-23). The wiring is Claude's.

It is a workflow, not an agent: code decides every step. The models only split, route, write SQL, set filters and write answers.

The steps (build_flow()):
1. start: a new message starts a new turn (no questions back asked yet).
2. decompose: the decomposer splits the message into stand-alone parts; an unclear part gets a question back. Then the rewrite
   check (rewrite_check.vote_check(), passed in) asks back about any part whose rewrite added what the user did not say.
3. run: decomposer.run_parts() runs the clear parts in order. Each goes to answer_one() (the router and its paths). A part that
   needs an earlier part's answer gets it filled in first (fill()). Unclear parts, and parts that need them, wait.
4. join, in code with no model call (to save an AI call, the author's aim): one reply. One answered part gives its answer alone;
   several give each answer under its stand-alone question; a waiting part gives its question back; parts beyond MAX_PARTS are
   named as not answered.
5. If something waits and fewer than max_asks questions back were asked in this turn: wait pauses the graph (interrupt) until the
   user replies. Then rewrite joins each unclear part with the reply into one question (the ask-back loop's rewriter), and the
   rewritten parts go back to step 2, so the decomposer checks them again. A question back about the whole message (nothing to
   answer, a message too long) takes the reply as the new message, with no model call. After max_asks, a part still unclear is
   named in the reply and the turn ends: no endless asking.
6. Chat memory: the stand-alone questions of answered parts are kept in the state, and the checkpointer keeps the state per chat
   (thread id), so the next message's follow-ups ("What about 2024?") reach the decomposer with them.

Every step that calls a model is passed in as a function, so the flow is tested offline (tests/test_flow.py).
Not built yet: query rewriting (docs/plan.md); until then fill() is passed in, and fill_in_code() is a plain stand-in.
"""
from typing import TypedDict

from kfc_absa.ask_back import MAX_ASKS
from kfc_absa.decomposer import EMPTY_ASK, MAX_PARTS, ask_decomposer, before_model, check_parts, decomposer_message, run_parts, whole

NO_ANSWER = "No answer was written for this question."
STILL_UNCLEAR = "I still could not tell what this asks after {n} questions back. Please ask it again in other words."
WAITS_FOR_ABOVE = "This waits for your answer to the question above."
STILL_WAITING = "Not answered: it needs a part that is still unclear."
NEEDS_MISSING = "Not answered: the part it needs has no answer."


class FlowState(TypedDict, total=False):
    message: str      # the text the decomposer splits now: the user's message, or the rewritten waiting parts
    history: list     # stand-alone questions answered earlier in this chat, oldest first
    split: object     # decomposer.Split
    done: list        # one plain entry per part, in order (entry()): the full answers stay out of the state, see build_flow()
    asks: int         # questions back asked in this turn
    reply: str        # what the user is shown
    log: list         # one entry per step, for tracing


def fill_in_code(question, earlier_question, earlier_text):
    """A plain stand-in for query rewriting (not built yet): the earlier part's answer goes with the question as context."""
    return f'{question}\n(The answer to the earlier question "{earlier_question}": {earlier_text})'


def model_decompose(model, system, cache=None, log=None, check=None):
    """decompose(message, history) -> Split: code first (before_model), else one decomposer call, checked by check_parts().
    cache: a ReplyCache (cache.py, Redis); its key is the decomposer's user message, so the chat history is part of it.
    check: check(split, message, history) -> split, run on the model's split (rewrite_check.vote_check()): a part whose rewrite added
    something the user did not say is asked back. None runs no check (notebook 14's saved runs)."""
    def call(user_message, message, history):
        reply, use, problems = ask_decomposer(model, message, history, system=system)
        if log is not None:
            log.append({"step": "decompose", "use": use, "problems": problems})
        return reply, problems

    def decompose(message, history):
        split = before_model(message)
        if split is not None:
            return split
        user = decomposer_message(message, history)
        if cache is None:
            reply, problems = call(user, message, history)
        else:
            reply, problems, _ = cache.ask(user, lambda u: call(u, message, history))
        if reply is None:
            return whole(message, problems or ["no reply"])
        split = check_parts(reply, message)
        return check(split, message, history) if check is not None and split.parts else split
    return decompose


def entry(d):
    """A decomposer.Done as plain values, for the graph's state: the checkpointer saves the state after every step, and the full
    answers hold tables (the found opinions, the SQL rows) that it cannot save."""
    return {"question": d.part.question, "from_text": d.part.from_text, "ask_back": d.part.ask_back, "needs": d.part.needs,
            "ran": d.result is not None, "text": getattr(d.result, "text", "") if d.result is not None else "", "note": d.note}


def waits_for_user(split, done):
    """True when the user has to be asked: a question back about the whole message, or an unclear part that did not run.
    done: entry() per part."""
    return bool(split.ask_back) or any(e["ask_back"] and not e["ran"] for e in done)


def join(split, done, asks, max_asks=MAX_ASKS):
    """The reply, in code. done: entry() per part. asks: questions back already asked in this turn; at max_asks an unclear part is
    not asked again."""
    if split.ask_back:
        return split.ask_back
    if not done:
        return EMPTY_ASK
    asking = asks < max_asks
    blocks = []
    for e in done:
        if e["ran"]:
            blocks.append((e["question"], e["text"] or NO_ANSWER))
        elif e["ask_back"]:
            body = e["ask_back"] if asking else STILL_UNCLEAR.format(n=max_asks)
            blocks.append((f'About "{e["from_text"]}":', body))
        elif e["note"].startswith("waits"):
            blocks.append((f'About "{e["from_text"]}":', WAITS_FOR_ABOVE if asking else STILL_WAITING))
        else:
            blocks.append((f'About "{e["from_text"]}":', NEEDS_MISSING))
    if len(blocks) == 1 and done[0]["ran"] and not split.not_answered:
        return blocks[0][1]
    text = "\n\n".join(f"{head}\n{body}" for head, body in blocks)
    if split.not_answered:
        cut = "; ".join(f'"{q}"' for q in split.not_answered)   # check_parts() keeps the cut questions as text
        text += f"\n\nNot answered (at most {MAX_PARTS} questions per message): {cut}"
    return text


def build_flow(decompose, answer_one, fill, rewrite, max_asks=MAX_ASKS, checkpointer=None, on_answer=None, rewrite_from="words"):
    """The compiled LangGraph flow. decompose(message, history) -> decomposer.Split (model_decompose()); answer_one(question) -> an
    object with .text (router.answer()); fill(question, earlier_question, earlier_text) -> question; rewrite(first, turns) -> one
    question (ask_back.model_rewriter()).
    A turn: app.invoke({"message": text}, config) with config = {"configurable": {"thread_id": chat id}}. When the user must be
    asked, the result has "__interrupt__": its [0].value["reply"] is shown to the user; resume with
    app.invoke(Command(resume=the user's reply), config). Otherwise result["reply"] is the reply. The next message on the same
    thread is a new turn with the chat's history.
    rewrite_from: "words" (default) joins the user's reply with the user's own words for the part, so a guess in the model's
    rewrite (the rewrite check's reason to ask) is not carried on; "question" uses the rewritten part (notebook 14's saved runs).
    on_answer(done): called with each decomposer.Done that ran, with its full answer (router.Routed: the SQL rows, the opinions
    found, the cited ids), for tests and tracing; the state keeps only entry()."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def start(state):
        return {"asks": 0, "history": state.get("history", []), "log": state.get("log", [])}

    def do_decompose(state):
        split = decompose(state["message"], state.get("history", []))
        return {"split": split, "log": state["log"] + [{"step": "decompose", "message": state["message"],
                                                        "parts": [p.question for p in split.parts],
                                                        "questions back": split.questions_back(), "problems": split.problems}]}

    def do_run(state):
        split = state["split"]
        done = [] if split.ask_back else run_parts(split, answer_one, fill)
        if on_answer is not None:
            for d in done:
                if d.result is not None:
                    on_answer(d)
        answered = [d.part.question for d in done if d.result is not None]   # not the filled-in text with an earlier answer
        return {"done": [entry(d) for d in done], "history": state.get("history", []) + answered,
                "log": state["log"] + [{"step": "run", "answered": answered,
                                        "waiting": [d.part.from_text for d in done if d.result is None]}]}

    def do_join(state):
        return {"reply": join(state["split"], state["done"], state["asks"], max_asks)}

    def decide(state):
        return "wait" if waits_for_user(state["split"], state["done"]) and state["asks"] < max_asks else END

    def wait(state):
        user_reply = interrupt({"reply": state["reply"], "questions_back": state["split"].questions_back()})
        return {"log": state["log"] + [{"step": "user replied", "reply": str(user_reply)}], "message": str(user_reply)}

    def do_rewrite(state):
        split, done, user_reply = state["split"], state["done"], state["message"]
        if split.ask_back:
            message = user_reply                        # nothing ran: the reply is the new message, no model call
        else:
            waiting = []
            for e in done:
                if e["ran"]:
                    continue
                if e["ask_back"]:
                    first = (e["from_text"] if rewrite_from == "words" else e["question"]) or e["question"] or e["from_text"]
                    waiting.append(rewrite(first, [{"asked": e["ask_back"], "reply": user_reply}]))
                else:
                    waiting.append(e["question"])       # a part that needed an unclear part; the decomposer marks "needs" again
            message = "\n".join(waiting)
        return {"message": message, "asks": state["asks"] + 1,
                "log": state["log"] + [{"step": "rewrite", "message": message}]}

    graph = StateGraph(FlowState)
    graph.add_node("start", start)
    graph.add_node("decompose", do_decompose)
    graph.add_node("run", do_run)
    graph.add_node("join", do_join)
    graph.add_node("wait", wait)
    graph.add_node("rewrite", do_rewrite)
    graph.add_edge(START, "start")
    graph.add_edge("start", "decompose")
    graph.add_edge("decompose", "run")
    graph.add_edge("run", "join")
    graph.add_conditional_edges("join", decide, ["wait", END])
    graph.add_edge("wait", "rewrite")
    graph.add_edge("rewrite", "decompose")
    return graph.compile(checkpointer=checkpointer or InMemorySaver(serde=serializer()))


# The state holds this project's data classes. LangGraph restores only the types it is told to allow (a safety rule: a saved state
# cannot make it build any class), so they are listed here.
STATE_TYPES = [("kfc_absa.decomposer", "Part"), ("kfc_absa.decomposer", "Split")]


def serializer(extra=()):
    """The checkpointer's serializer, allowing STATE_TYPES (and extra, for example test classes)."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    return JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES + list(extra))
