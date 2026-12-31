"""New test questions for the router (notebook 11, section 7).

The earlier test questions (notebooks 07 and 09) have few that need the numbers path or both paths, so another model (DeepSeek, not
the router's GLM) writes more, as the builder (Claude) must not write its own test data. The author checks every route. The prompt's
wording is Claude's; the routes are described by what the answer needs, with no example words (the author's rule, 2026-12-23).

One call per company user type (5 calls), each writing every route, so the routes share topics and the topic alone does not tell
them apart.
"""
from kfc_absa.clarity_eval import _askers_list, _data, ASKERS          # noqa: F401  (ASKERS: the 5 user types)
from kfc_absa.decomposer_eval import WRITER_MODEL                      # noqa: F401  (the question writer: DeepSeek)

ROUTE_KINDS = {
    "numbers": "the answer is only a count, share, average, ranking or comparison over all reviews; what customers wrote is not "
               "needed",
    "both": "the answer needs a count over all reviews and customers' own words. This includes every question about how "
            "customers feel about something or how they judge it, and every question whose answer depends on how often something "
            "comes up",
    "opinions": "the answer is only what customers wrote: examples, quotes or descriptions of what happened; how often it comes up "
                "does not matter",
    "neither": "no customer review could hold the answer",
}
# Version 2 (2026-12-28): "neither" no longer guesses what the reviews hold (nobody knows that before looking at the data, the
# author's rule); it is only a question not about the restaurant at all. Same as router v3.
ROUTE_KINDS_V2 = dict(ROUTE_KINDS, neither="the question is not about the restaurant or its customers' experience at all. Whether "
                      "the reviews hold an answer is never known before searching, so a question about the restaurant is never "
                      "neither")
PER_ROUTE = {"numbers": 3, "both": 3, "opinions": 1, "neither": 1}    # per user type: the earlier questions are mostly opinions
WRITER_MAX_TOKENS = 8000      # 8 short questions per call; DeepSeek thinks first


# Version 2, judgment questions (2026-12-25): version 1's "both" questions asked for the two things in so many words ("how often ...
# and what do they say"), so they did not test router v2's new rule. This set asks only for questions about how customers feel or
# judge something, with no count asked: the count is needed because of what the question means. Stated by meaning, no example words.
JUDGE_KINDS = {
    "both": "the question asks how customers feel about something or how they judge it, as one plain question. It asks for no "
            "count, share or ranking and for no second thing; still, a full answer needs how common each feeling is (a count over "
            "all reviews) and customers' words for why",
}
PER_ROUTE_JUDGE = {"both": 3}
# Off-topic questions (2026-12-28): with "neither" narrowed, few earlier questions are still "neither", so more are written.
PER_ROUTE_OFF = {"neither": 2}


def _system(kinds=None, per_route=None, extra=""):
    kinds, per_route = kinds or ROUTE_KINDS, per_route or PER_ROUTE
    listed = "\n".join(f"- {name}: {text}." for name, text in kinds.items())
    counts = ", ".join(f"{n} {name}" for name, n in per_route.items())
    spread = ("- Spread the ways over the same topics, so that the topic alone does not tell them apart.\n" if len(kinds) > 1
              else "- Spread the questions over different topics.\n")
    intro = ("The assistant answers a question in one of four ways, and your questions test whether it picks the right one:"
             if len(kinds) > 1 else
             "The assistant answers a question in one of four ways (numbers, both, opinions, neither), and your questions test whether\n"
             "it picks the right one. This time you write questions of this way only:")
    return f"""You write test questions for a chat assistant. {_data}

{intro}
{listed}

Who uses the assistant:
{_askers_list}

You write the questions of one of these users; the message names which one. Write {sum(per_route.values())} questions: {counts}.

Make the questions like real ones:
- Each question asks one thing.
{spread}- Vary the length. At least half are typed casually: lower case, no question mark, short forms or typos. One may be in Finnish.
- Some limit the question to a time or to star ratings.
- No two questions alike.{extra}

For each question, write "route", "question", and "why": one short sentence on why it needs that way.
Return JSON only: {{"questions": [{{"route": "numbers", "question": "...", "why": "..."}}]}}"""


ROUTE_WRITER_SYSTEM = _system()
ROUTE_WRITER_SYSTEM_JUDGE = _system(JUDGE_KINDS, PER_ROUTE_JUDGE)
ROUTE_WRITER_SYSTEM_OFF = _system({"neither": ROUTE_KINDS_V2["neither"]}, PER_ROUTE_OFF)

# Version 3 of the routes (2026-12-29), the same as router v3: a question that could be about the restaurant in any reading is not
# "neither" (the author: a wrong "neither" loses a real question without anyone noticing).
ROUTE_KINDS_V3 = dict(ROUTE_KINDS_V2, neither=ROUTE_KINDS_V2["neither"] + ". When a question could be about the restaurant in any "
                      "reading, it is not neither")

# New test questions (2026-12-29): router v3 and the safety net were changed after seeing the first test's answers, so they are
# scored on questions written afterwards. The hard cases are the kinds router v3 got wrong, stated by meaning, no example words.
PER_ROUTE_NEW = {"numbers": 2, "both": 2, "opinions": 2, "neither": 2}
HARD_CASES = """
- Make most questions hard to route: questions about the restaurant that ask for something the reviews may or may not hold, such
  as the company's own records; questions about how customers judge something that ask for no count; and questions near the line
  between two ways."""
ROUTE_WRITER_SYSTEM_NEW = _system(ROUTE_KINDS_V3, PER_ROUTE_NEW, HARD_CASES)


def route_writer_message(asker):
    return f"Write the questions of the {asker}."


def check_route_questions(reply, asker, seen=None, per_route=None):
    """(questions, problems). Keeps every question with a known route and some text, except repeats (also of questions in `seen`,
    a set of normalised texts, which it updates). Reports unknown routes, repeats and a wrong count per route. per_route: PER_ROUTE
    or PER_ROUTE_JUDGE."""
    per_route = per_route or PER_ROUTE
    if not isinstance(reply, dict) or not isinstance(reply.get("questions"), list):
        return [], [f"{asker}: no usable list of questions from the model"]
    seen = set() if seen is None else seen
    norm = lambda text: " ".join(str(text).lower().split())
    out, problems = [], []
    for n, q in enumerate(reply["questions"], 1):
        if not isinstance(q, dict):
            problems.append(f"{asker}, question {n} is not an object")
            continue
        route, text = str(q.get("route") or "").strip().lower(), str(q.get("question") or "").strip()
        if route not in per_route:
            problems.append(f"{asker}, question {n} has an unknown route: {q.get('route')!r}")
            continue
        if not text:
            problems.append(f"{asker}, question {n} has no text")
            continue
        if norm(text) in seen:
            problems.append(f"{asker}, question {n} is a repeat: {text!r}"[:200])
            continue
        seen.add(norm(text))
        out.append({"asker": asker, "route": route, "question": text, "why": str(q.get("why") or "").strip()})
    for route, want in per_route.items():
        got = sum(q["route"] == route for q in out)
        if got != want:
            problems.append(f"{asker}: {got} questions of route {route!r}, not {want}")
    return out, problems


def ask_route_writer(model, asker, system=None):
    """(reply, use, problems): one writer call. model: llm.langchain_chat(WRITER_MODEL, max_tokens=WRITER_MAX_TOKENS,
    temperature=None)."""
    from kfc_absa.llm import ask_json
    return ask_json(model, system or ROUTE_WRITER_SYSTEM, route_writer_message(asker))


# The route check (2026-12-28, the author's call: another AI, not the builder, checks the routes). DeepSeek reads each question
# with the same route definitions the writer had and picks a route, blind: it never sees the marks. Where it agrees with the mark,
# the route stands; the disagreements are listed for a decision. Questions go in batches, numbered, so one call checks many.
CHECK_MODEL = "qwen/qwen4-35b-a3b"   # a maker other than the writer (DeepSeek) and the router (GLM)
CHECK_BATCH = 42             # 168 questions in 4 calls
CHECK_MAX_TOKENS = 16000


def _check_system(kinds=None):
    v1 = kinds is None
    listed = "\n".join(f"- {name}: {text}." for name, text in (kinds or ROUTE_KINDS).items())
    judge = ("""Judge each question alone, by what it asks; do not judge
whether the reviews will hold the answer, except for "neither": no customer review could hold it.""" if v1 else
             """Judge each question alone, by what it asks. Never judge
whether the reviews hold the answer: nobody knows that before searching them.""")
    return f"""You check test questions for a chat assistant. {_data}

The assistant answers a question in one of four ways:
{listed}

You get numbered questions. For each, decide which way its answer needs. {judge}

For each question, write "n" (its number), "route", and "why": one short sentence.
Return JSON only: {{"routes": [{{"n": 1, "route": "numbers", "why": "..."}}]}}"""


ROUTE_CHECK_SYSTEM = _check_system()
# Version 2 (2026-12-28, the author's call): the 113 earlier routes were the builder's marks, so they are replaced. DeepSeek marks
# every question and Qwen checks blind, both with this prompt (ROUTE_KINDS_V2); the author decides where they disagree.
ROUTE_CHECK_SYSTEM_V2 = _check_system(ROUTE_KINDS_V2)
MARK_MODEL = WRITER_MODEL
ROUTE_CHECK_SYSTEM_V3 = _check_system(ROUTE_KINDS_V3)


def route_check_message(questions):
    return "\n".join(f"{n}. {q}" for n, q in enumerate(questions, 1))


def check_route_check(reply, count):
    """({number: (route, why)}, problems) for a batch of `count` questions."""
    if not isinstance(reply, dict) or not isinstance(reply.get("routes"), list):
        return {}, ["no usable list of routes from the model"]
    out, problems = {}, []
    for r in reply["routes"]:
        if not isinstance(r, dict):
            continue
        n, route = r.get("n"), str(r.get("route") or "").strip().lower()
        if not isinstance(n, int) or not 1 <= n <= count or route not in ROUTE_KINDS:
            problems.append(f"bad entry: {r!r}"[:200])
            continue
        out[n] = (route, str(r.get("why") or "").strip())
    missing = [n for n in range(1, count + 1) if n not in out]
    if missing:
        problems.append(f"no route for questions {missing}")
    return out, problems


def ask_route_check(model, questions, system=None):
    """(reply, use, problems): one check call for a batch of questions. system: ROUTE_CHECK_SYSTEM (default) or _V2."""
    from kfc_absa.llm import ask_json
    return ask_json(model, system or ROUTE_CHECK_SYSTEM, route_check_message(questions))
