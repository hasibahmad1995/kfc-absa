"""The router: a model reads a question and decides which path answers it.

The design is the author's (docs/plan.md, 2026-12-21): a question can be qualitative, quantitative, both, or neither, and SQL can back
up a qualitative answer even when the question asks for no number. The prompt wording is Claude's.

The 4 routes:
- opinions: the search finds what customers said (rag_search.py, rag_answer.py). It cannot count: it returns only the best matches.
- numbers:  a database query counts, averages, ranks or compares over all reviews (text_to_sql.py). It cannot say what customers said.
- both:     both paths run, and the answer shows the numbers and the opinions together.
- neither:  the reviews cannot answer the question; no path runs.

The steps:
1. router_system() and reply_schema() give the prompt and the reply's shape. The AI service forces the reply into that shape
   (structured output), so the model can pick only one of the 4 routes and must give a reason.
2. check_route() checks the reply. A reply that is not one of the 4 routes gives route None, with the problem.
3. answer() runs the paths the route needs. The paths are passed in as functions, so this file makes no API calls itself and can be
   tested offline.

ask_router() makes the model call; with a ReplyCache (cache.py, Redis) the same question gets the same route every time
(router_settings() gives the cache its settings id).
"""
from dataclasses import dataclass, field

from kfc_absa.cache import settings_id
from kfc_absa.planner import PLANNER_MAX_TOKENS, PLANNER_MODEL, PLANNER_PROVIDER, PLANNER_REASONING

ROUTES = ("opinions", "numbers", "both", "neither")

ROUTER_MODEL = PLANNER_MODEL               # the same small model and settings as the planner: a route is a small choice
ROUTER_PROVIDER = PLANNER_PROVIDER
ROUTER_REASONING = PLANNER_REASONING
ROUTER_MAX_TOKENS = PLANNER_MAX_TOKENS

ROUTER_SYSTEM_V1 = """You decide how a question about customer reviews is answered.

The data: Google Maps reviews of one restaurant. Each review has its stars (1 to 5), its date and its text. Each review is split
into opinions. Each opinion has a feeling (positive, negative or neutral) and one or more topics.

There are two ways to answer:
- Search: finds the opinions that answer the question and shows what customers said, in their own words. It cannot count: it
  returns only the best matches, not all of them.
- Database query: counts, averages, ranks and compares over all reviews and opinions. It cannot say what customers said.

Pick one route:
- "opinions": the question asks what customers said, felt or experienced, and the answer needs no number, ranking or "how often".
- "numbers": the question asks for a count, share, average, ranking or comparison, and the answer needs nothing of what customers
  said.
- "both": the answer needs both: a number, ranking or "how often" from the database, and what customers said from the search. This
  includes a question with no number word whose answer still depends on how often something comes up, such as what comes up most.
- "neither": the question asks for something these reviews do not hold.

In "reason", say in one sentence what in the question decides the route.

Reply with JSON only."""


# Version 2 (2026-12-25, the author's call after notebook 14's demo): version 1 sent "Is the food at KFC Itis good overall?" to
# "numbers" only, because "opinions" and "numbers" were defined by what the answer does not need, and a judgment question fit
# "numbers". The author's design (docs/plan.md, 2026-12-21): the database can back up a qualitative answer. So: "numbers" and
# "opinions" only when the question asks for just one of them; every question about how customers feel about or judge something
# gets both, the number for how common each feeling is and the customers' words for why. Stated by meaning (no word lists), for
# any topic. Also the restaurant names from the database instead of "one restaurant", as the decomposer v5.
ROUTER_SYSTEM_V2 = """You decide how a question about the customer reviews of a company's restaurants is answered.

The data: Google Maps reviews of these restaurants: {restaurants}. Each review has its restaurant, its stars (1 to 5), its date and
its text. Each review is split into opinions. Each opinion has a feeling (positive, negative or neutral) and one or more topics.

There are two ways to answer:
- Search: finds the opinions that answer the question and shows what customers said, in their own words. It cannot count: it
  returns only the best matches, not all of them.
- Database query: counts, averages, ranks and compares over all reviews and opinions. It cannot say what customers said.

Pick one route:
- "numbers": the question asks only for a count, share, average, ranking or comparison, and nothing of what customers said.
- "opinions": the question asks only what customers said or experienced, and how often it comes up does not matter to the answer.
- "both": the answer needs both. This includes every question about how customers feel about something or how they judge it: the
  number shows how common each feeling is, and the customers' words show why. It also includes a question with no number word
  whose answer still depends on how often something comes up, such as what comes up most.
- "neither": the question asks for something these reviews do not hold.

In "reason", say in one sentence what in the question decides the route.

Reply with JSON only."""
# Version 3 (2026-12-28): v2's "neither" (the reviews do not hold it) asked the router to guess what the reviews say before any
# search. Nobody knows that without looking at the data (the author's rule), so "neither" now means only a question that is not
# about the restaurants at all; whether the reviews hold an answer is found by the search, which then says so. A wrong "neither"
# loses a real question in odd wording without anyone noticing; a wrong search only finds nothing and says so (the author, same day).
ROUTER_SYSTEM_V3 = ROUTER_SYSTEM_V2.replace(
    '- "neither": the question asks for something these reviews do not hold.',
    '- "neither": the question is not about these restaurants or their customers\' experience at all. Never guess whether the\n'
    '  reviews hold an answer: that is not known before searching, so a question about the restaurants is never "neither". When a\n'
    '  question could be about the restaurants in any reading, do not pick "neither".')
assert ROUTER_SYSTEM_V3 != ROUTER_SYSTEM_V2
ROUTER_SYSTEM = ROUTER_SYSTEM_V3        # the default since 2026-12-28; a template: see router_system()


def router_system(restaurants):
    """The router's prompt, with the restaurant names read from the database (database.restaurants())."""
    return ROUTER_SYSTEM.format(restaurants=", ".join(restaurants))


def reply_schema():
    """The reply's shape for structured output: one of the 4 routes and a reason."""
    return {"name": "route", "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": ["route", "reason"],
                       "properties": {"route": {"type": "string", "enum": list(ROUTES)},
                                      "reason": {"type": "string", "description": "one sentence: what in the question decides the route"}}}}


def check_route(reply):
    """(route, reason, problems). route is None when the reply holds no known route."""
    if not isinstance(reply, dict):
        return None, "", [f"the reply is not a JSON object: {reply!r}"[:200]]
    route, reason = reply.get("route"), reply.get("reason")
    problems = []
    if not isinstance(reason, str) or not reason.strip():
        problems.append("no reason given")
        reason = ""
    if not isinstance(route, str) or route.strip().lower() not in ROUTES:
        return None, reason.strip(), problems + [f"unknown route {route!r}"]
    return route.strip().lower(), reason.strip(), problems


def ask_router(client, question, system, schema=None):
    """(reply, problems): one router call with the default settings."""
    from kfc_absa.llm import chat_json
    if system is None:
        raise ValueError("system: the prompt is built from the data, router_system(restaurants)")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    reply, _, problems = chat_json(client, ROUTER_MODEL, msgs, provider=ROUTER_PROVIDER, reasoning=ROUTER_REASONING,
                                   max_tokens=ROUTER_MAX_TOKENS, tries=1, schema=schema or reply_schema())
    return reply, problems


def router_settings(system, schema=None):
    """The settings id for the router's cache: everything that shapes the reply."""
    return settings_id(ROUTER_MODEL, ROUTER_PROVIDER, ROUTER_REASONING, ROUTER_MAX_TOKENS, system,
                       schema or reply_schema())


NEITHER = "The reviews cannot answer this question."
NOT_ROUTED = "The question could not be routed."


@dataclass
class Routed:
    question: str
    route: str | None
    reason: str = ""
    numbers: object = None            # what numbers(question) returned (a text_to_sql.Result), or None if that path did not run
    opinions: object = None           # what opinions(question) returned (a rag_answer.Answer), or None if that path did not run
    text: str = ""                    # the answer shown to the user
    problems: list = field(default_factory=list)


def numbers_text(result):
    """The numbers part of the answer, from a text_to_sql.Result."""
    if result.answer:
        return result.answer
    if result.cannot_answer:
        return f"The database cannot answer this: {result.cannot_answer}"
    if result.error:
        return "The database query failed."
    return "No answer was written from the database result."


def answer(question, route, reason, numbers, opinions, search_neither=True):
    """Run the paths the route needs. numbers(question) -> text_to_sql.Result; opinions(question) -> rag_answer.Answer.
    "both" runs both and shows the two answers together, each under its own heading, so the reader sees which part comes from the
    counts and which from the opinions.

    search_neither (the safety net, the author's call 2026-12-29): "neither" still runs the opinions path, because a router can
    misjudge a real question asked in odd words, and a wrong "neither" loses it without anyone noticing. If the reviews answer it
    (the answer model says found), that answer is shown; if not, the "neither" reply. False: the old behaviour, no path runs."""
    out = Routed(question, route, reason)
    if route is None:
        out.text = NOT_ROUTED
        return out
    if route == "neither":
        if search_neither:
            out.opinions = opinions(question)
            if out.opinions.found:
                out.text = out.opinions.text
                return out
        out.text = f"{NEITHER} {reason}".strip()
        return out
    if route in ("numbers", "both"):
        out.numbers = numbers(question)
    if route in ("opinions", "both"):
        out.opinions = opinions(question)
    if route == "numbers":
        out.text = numbers_text(out.numbers)
    elif route == "opinions":
        out.text = out.opinions.text
    else:
        out.text = f"From the database (all reviews):\n{numbers_text(out.numbers)}\n\nFrom the opinions:\n{out.opinions.text}"
    return out
