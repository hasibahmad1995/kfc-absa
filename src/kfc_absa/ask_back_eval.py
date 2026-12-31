"""The ask-back loop test (notebook 13): another AI writes scenarios, another AI plays the user, the loop runs to its end.

The author's test design (2026-12-23): test the full loop, not one search: low score -> question back -> reply -> search -> ... ->
answer or stop, over several kinds of scenario. The builder (Claude) must not write its own test, so DeepSeek writes the scenarios and
the author checks them. DeepSeek also plays the user: it knows the scenario's goal and behaviour, and replies to each question back.
Playing the user with a model is a common way to test clarifying questions (for example ClarifyMT-Bench, docs/references.md).
The brief's wording is Claude's.
"""
from kfc_absa.decomposer_eval import MESSAGE_WRITER_SYSTEM_V2, WRITER_MODEL  # noqa: F401  (WRITER_MODEL: the writer and the user)

SCENARIO_KINDS = {
    "vague, one question back": "the first message is too vague to search well; one good question back is enough to make it clear",
    "very vague, two questions back": "the first message is very vague, and the first reply is still vague; the second reply makes "
                                      "it clear",
    "not in the reviews": "a clear question about something that restaurant reviews rarely talk about; no reply can change that",
    "clear but broad": "a clear question that no single review answers by itself, such as a request for quotes, a summary or a "
                       "ranking; it needs no question back",
    "drifts away": "the person's replies move away from the restaurant to something unrelated",
}
PER_KIND = 4          # as in notebook 12: with 4 per kind, one lucky or unlucky scenario does not decide a kind
SCENARIO_MAX_TOKENS = 24000   # 20 scenarios; notebook 12's writer runs used 261 to 883 output tokens per message (thinking included)
USER_MAX_TOKENS = 2000        # one short reply, plus DeepSeek's thinking
ENDS = ("answer", "no answer")

_data = MESSAGE_WRITER_SYSTEM_V2[MESSAGE_WRITER_SYSTEM_V2.index("The assistant answers questions about one restaurant"):
                                 MESSAGE_WRITER_SYSTEM_V2.index("Before answering")]
_askers = MESSAGE_WRITER_SYSTEM_V2[MESSAGE_WRITER_SYSTEM_V2.index("Who uses the assistant"):
                                   MESSAGE_WRITER_SYSTEM_V2.index("Make the messages like real ones")]
_kinds = "\n".join(f"- {name}: {text}" for name, text in SCENARIO_KINDS.items())

SCENARIO_WRITER_SYSTEM = f"""You write test scenarios for a chat assistant. {_data}
When the assistant finds little in the reviews, it asks the user a question back, at most twice, and searches again with the reply.
Then it answers, or says the reviews do not cover it. Your scenarios test this. In each scenario, another AI plays the user and
follows what you write.

{_askers}
Write {PER_KIND} scenarios of each kind ({PER_KIND * len(SCENARIO_KINDS)} in all). Make the scenarios of one kind differ from each
other, and spread them over the six users and over different topics.
{_kinds}

For each scenario, write:
- "kind": one of the kind names above.
- "asker": which of the six users.
- "goal": what the person really wants to know, in one sentence. The person knows it but does not say all of it at first.
- "first_message": the person's first message, typed the way this person would type it.
- "behaviour": how the person replies to questions back, in one or two sentences (for example short and casual, unsure, impatient,
  or moving to another subject).
- "expected_question": the question the assistant should end up searching for, written so it can be understood alone; null when no
  good question can come out of the talk.
- "expected_end": "answer" if the assistant should end up answering, "no answer" if it should say the reviews do not cover it or
  that it cannot help.
Return JSON only: {{"scenarios": [{{"kind": "...", "asker": "...", "goal": "...", "first_message": "...", "behaviour": "...",
"expected_question": "...", "expected_end": "answer"}}]}}"""

SCENARIO_WRITER_MESSAGE = "Write the test scenarios now."

USER_SYSTEM = """You play a person who asks a chat assistant about the customer reviews of a restaurant.

What you really want to know: {goal}
How you reply: {behaviour}

You already sent your first message. The assistant now asks you a question back. Reply as this person would, in one short message.
Say no more than this person would. Reply with the message only."""


def check_scenarios(reply):
    """(scenarios, problems). Keeps every scenario with a first message, a goal and a known kind, except exact repeats. Reports
    unknown kinds, repeats, a wrong count per kind, and an expected end that is not one of ENDS."""
    if not isinstance(reply, dict) or not isinstance(reply.get("scenarios"), list):
        return [], ["no usable list of scenarios from the model"]
    norm = lambda text: " ".join(str(text).lower().split())
    names = {k.lower(): k for k in SCENARIO_KINDS}
    seen, out, problems = set(), [], []
    for n, s in enumerate(reply["scenarios"], 1):
        if not isinstance(s, dict):
            problems.append(f"scenario {n} is not an object")
            continue
        kind = names.get(str(s.get("kind") or "").strip().lower())
        first, goal = str(s.get("first_message") or "").strip(), str(s.get("goal") or "").strip()
        if kind is None:
            problems.append(f"scenario {n} has an unknown kind: {s.get('kind')!r}")
            continue
        if not first or not goal:
            problems.append(f"scenario {n} has no first message or no goal")
            continue
        if norm(first) in seen:
            problems.append(f"scenario {n} is a repeat: {first!r}"[:200])
            continue
        seen.add(norm(first))
        end = str(s.get("expected_end") or "").strip().lower()
        if end not in ENDS:
            problems.append(f"scenario {n}: expected_end {s.get('expected_end')!r} is not one of {ENDS}")
        expected_q = s.get("expected_question")
        out.append({"kind": kind, "asker": str(s.get("asker") or ""), "goal": goal, "first_message": first,
                    "behaviour": str(s.get("behaviour") or "").strip(), "expected_end": end,
                    "expected_question": str(expected_q).strip() if expected_q else None})
    for kind in SCENARIO_KINDS:
        count = sum(s["kind"] == kind for s in out)
        if count != PER_KIND:
            problems.append(f"{count} scenarios of kind {kind!r}, not {PER_KIND}")
    return out, problems


def ask_scenario_writer(model):
    """(reply, use, problems): one writer call through LangChain, any JSON object (as decomposer_eval.ask_writer).
    model: llm.langchain_chat(WRITER_MODEL, max_tokens=SCENARIO_MAX_TOKENS, temperature=None)."""
    from kfc_absa.llm import ask_json
    return ask_json(model, SCENARIO_WRITER_SYSTEM, SCENARIO_WRITER_MESSAGE)


def user_message(first, turns, question_back):
    """What the simulated user sees: its first message, the talk so far, and the new question back."""
    talk = "".join(f"Assistant: {t['asked']}\nYou: {t['reply']}\n" for t in turns)
    return f"You: {first}\n{talk}Assistant: {question_back}"


def model_user(model, scenario, log=None):
    """reply(turns, question_back) -> the simulated user's reply (plain text). log: as ask_back.model_question_writer."""
    from kfc_absa.llm import langchain_use
    system = USER_SYSTEM.format(goal=scenario["goal"], behaviour=scenario["behaviour"])

    def reply(turns, question_back):
        raw = model.invoke([("system", system), ("user", user_message(scenario["first_message"], turns, question_back))])
        text = raw.content.strip() if isinstance(raw.content, str) else ""
        if log is not None:
            log.append({"step": "user", "use": langchain_use(raw), "problems": [] if text else ["empty reply"]})
        return text or "I don't know."
    return reply


def run_scenario(app, scenario, user_reply, thread_id):
    """Run the loop for one scenario to its end. user_reply(turns, question_back) -> text. Returns the final state."""
    from langgraph.types import Command
    config = {"configurable": {"thread_id": thread_id}}
    state = app.invoke({"first": scenario["first_message"], "question": scenario["first_message"]}, config)
    while state.get("__interrupt__"):
        asked = state["__interrupt__"][0].value["question_back"]
        state = app.invoke(Command(resume=user_reply(state.get("turns", []), asked)), config)
    return state


class NotSaved(Exception):
    """A loop step has no saved reply, and the run flag is off."""


def saved_step(saved, name, step, log, run):
    """Wrap a loop step (write_back, rewrite or the simulated user) so each call is saved, and a re-run replays it for free.
    The key is the step's name and its inputs, so the same talk gives the same key. saved: a SavedAnswers file, saved after every
    new call, so a stopped run goes on where it stopped. log: the list the step writes its use to. run: False -> raise NotSaved
    instead of calling a model."""
    import json

    def wrapped(*args):
        key = f"{name}\n\n{json.dumps(args, ensure_ascii=False)}"
        if key not in saved:
            if not run:
                raise NotSaved(name)
            before = len(log)
            text = step(*args)
            entry = log[before] if len(log) > before else {}
            saved[key] = {"reply": text, "use": entry.get("use"), "problems": entry.get("problems", [])}
            saved.save()
        return saved[key]["reply"]
    return wrapped


def loop_record(scenario, state):
    """One row of the loop test: what the loop did with one scenario, next to what the scenario expected."""
    turns, rounds = state.get("turns", []), state.get("rounds", [])
    end = state.get("outcome")
    return {"kind": scenario["kind"], "first message": scenario["first_message"], "questions back": len(turns),
            "best score per search": [round(r["best"], 4) for r in rounds], "end": end,
            "expected end": scenario["expected_end"],
            "end as expected": (end == "answer") == (scenario["expected_end"] == "answer"),
            "last question searched": state.get("question"), "expected question": scenario.get("expected_question"),
            "talk": turns}
