"""The ask-back loop: search, and when the search finds little, ask the user back, rewrite the question with the reply, search again.

The design is the author's (2026-12-23): low score -> ask a good question back -> the user replies -> search again -> ... until the
score is high, so the system drives the user towards a question the reviews can answer. A stop after MAX_ASKS questions back keeps a
user from getting stuck (notebook 13, step 1: some good questions always score low). The prompts' wording is Claude's.

It is a workflow, not an agent: code decides every step (score high -> answer; low -> ask back; MAX_ASKS asked -> stop). The models
only write the question back and rewrite the question. Built with LangGraph (the author's choice of tools, 2026-12-23): a graph of
steps, and interrupt() pauses it to wait for the user's reply; a checkpointer keeps the state between the pause and the reply (thread
id = one chat). The same pause will serve the chat memory later.

The steps (build_loop()):
1. search: the search (passed in) finds opinions with the reranker's scores; best = the highest score.
2. decide (code): best >= threshold -> answer; MAX_ASKS questions back already asked -> stop ("not covered"); else ask back.
3. write_back: a model writes one question back, from the user's words and the topics of the opinions found.
4. wait: interrupt() pauses until the user replies. Kept apart from write_back: on resume LangGraph runs the paused step again from
   its start, and the model call must not run twice.
5. rewrite: a model joins the first question, the questions back and the replies into one stand-alone question. Back to 1.

The threshold is not set here: notebook 13 takes it from data (its step 1). The search, the question writer and the rewriter are passed
in as functions, so the loop is tested offline.
"""
from typing import TypedDict

from kfc_absa.llm import ask_structured  # lives in llm.py; imported here too for notebook 14 and clarity.py

MAX_ASKS = 2     # a product choice, not tuned: two questions back, then the user gets an answer or a clear "not covered"

ASK_BACK_SYSTEM = """You help a user ask about the customer reviews of a restaurant.

The search found little that answers the user's question. Write one short question back to the user, so they can say what they want
to know.
- Build on the user's words and on what the user has already said.
- You get the topics of the reviews the search found. If they help, offer the most likely ones as choices.
- Ask about one thing only. Do not answer the question.

Reply with JSON only."""

# Version 2 (2026-12-23): for the clarity classifier's route (notebook 13, section 9). The question back is asked because the
# question is unclear, not because the search found little, so the reason given to the model changes; the rest is the same.
ASK_BACK_SYSTEM_V2 = """You help a user ask about the customer reviews of a restaurant.

The user's question is not clear: it is hard to tell what it asks about. Write one short question back to the user, so they can say
what they want to know.
- Build on the user's words and on what the user has already said.
- You get the topics of the reviews the search found for the question. If they help, offer the most likely ones as choices.
- Ask about one thing only. Do not answer the question.

Reply with JSON only."""

# Version 3 (2026-12-24): the author's check of version 2 (notebook 13, section 9) found four faults; each fix is the author's call,
# the wording is Claude's.
# 1. It asked "which restaurant?" although the reviews are about one: the message now lists the restaurants, read from the database
#    (reviews.restaurant), and the model asks which one only when there is more than one.
# 2. It guessed what a word like "it" or "that" points to ("should we push it more" -> "pushy staff"): now it asks instead.
# 3. It offered "the overall experience" for "is everything up to standard": every choice must now be narrower than the question.
# 4. It wrote "food (7 reviews)" from the count of the best 10 opinions: the message now gives topic names only, most common first.
ASK_BACK_SYSTEM_V3 = """You help a user ask about the customer reviews of restaurants.

The user's question is not clear: it is hard to tell what it asks about. Write one short question back to the user, so they can say
what they want to know.
- Build on the user's words and on what the user has already said.
- You get the restaurants the reviews are about. Ask which one only when there is more than one.
- If a word points to something the user has not said, ask what it is. Do not guess.
- You get the topics of the reviews the search found for the question, most common first. If they help, offer the most likely ones
  as choices. Every choice must be narrower than the question.
- Ask about one thing only. Do not answer the question.

Reply with JSON only."""

REWRITE_SYSTEM = """You rewrite a user's question about the customer reviews of a restaurant.

You get the user's first question, the questions the system asked back, and the user's replies. Write one question that says what the
user now wants to know, so it can be understood alone.
- Use what the replies add. Keep the user's meaning, and add nothing the user did not say.
- If a reply changes the subject, follow the reply.
- If the replies add nothing, keep the first question.

Reply with JSON only."""

FALLBACK_QUESTION_BACK = "Could you say a bit more about what you want to know from the reviews?"


def ask_back_schema():
    return {"name": "question_back", "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": ["question_back"],
                       "properties": {"question_back": {"type": "string", "description": "one short question to the user"}}}}


def rewrite_schema():
    return {"name": "rewritten", "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": ["question"],
                       "properties": {"question": {"type": "string", "description": "the user's question, understood alone"}}}}


def _talk(turns):
    return "\n".join(f"- System asked: {t['asked']}\n  User replied: {t['reply']}" for t in turns) or "none"


def ask_back_message(first, question, turns, topics):
    """The question writer's user message. topics: [(topic, count)] of the opinions found, most first."""
    listed = ", ".join(f"{t} ({n})" for t, n in topics) or "none"
    return (f"The user's first question: {first}\nThe question searched now: {question}\n"
            f"Questions back so far:\n{_talk(turns)}\nTopics of the reviews found (how many of the best 10): {listed}")


def ask_back_message_v3(first, question, turns, topics, restaurants):
    """The question writer's user message for ASK_BACK_SYSTEM_V3. topics: as for ask_back_message(), but only the names are sent (the
    counts are of the best 10 opinions, and the model reported them as review counts). restaurants: the names from the database."""
    names = ", ".join(t for t, _ in topics) or "none"
    return (f"Restaurants the reviews are about: {', '.join(restaurants)}\nThe user's first question: {first}\n"
            f"The question searched now: {question}\nQuestions back so far:\n{_talk(turns)}\n"
            f"Topics of the reviews found, most common first: {names}")


def rewrite_message(first, turns):
    return f"The user's first question: {first}\nQuestions back and replies:\n{_talk(turns)}"


def found_topics(found, topics_of, top=10):
    """[(topic, count)] over the best `top` opinions found, most first (ties: by name). found: [(opinion id, score)];
    topics_of: {opinion id: set of topics} (from the database)."""
    counts = {}
    for opinion_id, _ in found[:top]:
        for t in topics_of.get(opinion_id, ()):
            counts[t] = counts.get(t, 0) + 1
    return sorted(counts.items(), key=lambda x: (-x[1], x[0]))



def model_question_writer(model, log=None, system=None, message=None):
    """write_back(first, question, turns, topics) -> a question back, by the model. A failed call gives FALLBACK_QUESTION_BACK.
    log: a list that gets one entry per call (use and problems), for the cost and the record. system: ASK_BACK_SYSTEM (default),
    ASK_BACK_SYSTEM_V2 or ASK_BACK_SYSTEM_V3. message: makes the user message from (first, question, turns, topics); default
    ask_back_message(). For version 3: functools.partial(ask_back_message_v3, restaurants=...)."""
    message = message or ask_back_message

    def write_back(first, question, turns, topics):
        reply, use, problems = ask_structured(model, system or ASK_BACK_SYSTEM, message(first, question, turns, topics),
                                              ask_back_schema())
        text = (reply or {}).get("question_back", "").strip() if isinstance(reply, dict) else ""
        if log is not None:
            log.append({"step": "write_back", "use": use, "problems": problems})
        return text or FALLBACK_QUESTION_BACK
    return write_back


def model_rewriter(model, log=None):
    """rewrite(first, turns) -> one stand-alone question, by the model. A failed call keeps the question and adds the last reply."""
    def rewrite(first, turns):
        reply, use, problems = ask_structured(model, REWRITE_SYSTEM, rewrite_message(first, turns), rewrite_schema())
        text = (reply or {}).get("question", "").strip() if isinstance(reply, dict) else ""
        if log is not None:
            log.append({"step": "rewrite", "use": use, "problems": problems})
        return text or f"{first} ({turns[-1]['reply']})"
    return rewrite


class LoopState(TypedDict, total=False):
    first: str            # the user's first question
    question: str         # the question searched now
    turns: list           # [{"asked": question back, "reply": the user's reply}]
    rounds: list          # one entry per search: {"question", "best", "found"}
    pending: str          # the question back waiting for a reply
    outcome: str          # "answer" or "not covered"


def build_loop(search, write_back, rewrite, threshold, topics_of, max_asks=MAX_ASKS, checkpointer=None):
    """The compiled LangGraph loop. search(question) -> [(opinion id, score)], best first. write_back and rewrite: see
    model_question_writer() and model_rewriter(). threshold: a best score at or above it is "found". topics_of: see found_topics().
    Start with app.invoke({"first": q, "question": q}, config); when it pauses, result["__interrupt__"][0].value["question_back"]
    is the question to the user; resume with app.invoke(Command(resume=reply), config)."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def do_search(state):
        found = search(state["question"])
        best = float(found[0][1]) if found else 0.0
        return {"rounds": state.get("rounds", []) + [{"question": state["question"], "best": best, "found": found}]}

    def decide(state):
        if state["rounds"][-1]["best"] >= threshold:
            return "answer"
        return "stop" if len(state.get("turns", [])) >= max_asks else "write_back"

    def do_write_back(state):
        last = state["rounds"][-1]
        return {"pending": write_back(state["first"], state["question"], state.get("turns", []),
                                      found_topics(last["found"], topics_of))}

    def wait(state):
        reply = interrupt({"question_back": state["pending"]})
        return {"turns": state.get("turns", []) + [{"asked": state["pending"], "reply": str(reply)}], "pending": ""}

    def do_rewrite(state):
        return {"question": rewrite(state["first"], state["turns"])}

    graph = StateGraph(LoopState)
    graph.add_node("search", do_search)
    graph.add_node("write_back", do_write_back)
    graph.add_node("wait", wait)
    graph.add_node("rewrite", do_rewrite)
    graph.add_node("answer", lambda state: {"outcome": "answer"})
    graph.add_node("stop", lambda state: {"outcome": "not covered"})
    graph.add_edge(START, "search")
    graph.add_conditional_edges("search", decide, ["answer", "stop", "write_back"])
    graph.add_edge("write_back", "wait")
    graph.add_edge("wait", "rewrite")
    graph.add_edge("rewrite", "search")
    graph.add_edge("answer", END)
    graph.add_edge("stop", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
