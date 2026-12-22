"""The planner, part 1: self-query. A model reads a question and writes the search filters itself.

LangChain's self-query retriever and LlamaIndex's auto-retrieval work the same way: code describes the filterable columns, and the model
fills them in. The steps:

1. filter_options(con) reads what the database holds, fresh each time: the topics with their descriptions, the feelings, the lowest and
   highest stars, and the first and last review day. Nothing is typed in by hand, so new data needs no code change.
2. planner_system() and reply_schema() turn those options into the prompt and the reply's shape. The AI service forces the reply into
   that shape (structured output), so the model can fill only the 4 filters search_filters.py knows.
   A topic list longer than MAX_LISTED is too long for the prompt. Then shortlist() keeps the SHORTLIST topics closest to the
   question, and the model picks from those (the same idea as text-to-SQL systems that first find the tables and values a question
   needs). Matching words to one topic by meaning alone was often wrong (notebook 10, section 6), so the model still makes the choice.
3. check_plan() checks the reply. Every filter must copy the words of the question that ask for it. A filter whose words are not in the
   question is dropped, and so are values the database does not have.
4. widen() drops a topic filter that leaves fewer opinions than the answer step reads (ANSWER_K). Date, stars and feeling stay.
5. The checked filter goes to search_filters.py and the search, which were built before (notebook 08).

ask_planner() makes the model call; with a ReplyCache (cache.py, Redis) the same question gets the same reply every time
(planner_settings() gives the cache its settings id).
"""
import re
from collections import Counter
from datetime import date

import numpy as np

from kfc_absa import search_filters
from kfc_absa.cache import settings_id
from kfc_absa.database import vectors_of
from kfc_absa.rag_search import ANSWER_K, filtered_ids

PLANNER_MODEL = "z-ai/glm-5.3-flash"    # the answer model; a filter is a small task
PLANNER_PROVIDER = "z-ai"
PLANNER_REASONING = {"effort": "low"}     # the model must think (max, high, low). low: as many right opinions as max, about 3 times
                                         # faster, no reply cut off (notebook 10, section 10). Sections 4 to 9 ran at max
MAX_LISTED = 50                         # longer topic lists are shortlisted for each question
SHORTLIST = 10                          # how many topics a long list is cut to
NEAREST_OPINIONS = 20                   # how many of the closest opinions vote on the shortlist
FILTERS = ("topics", "sentiment", "stars", "date")


def filter_options(con):
    """What the filters can hold, read from the database: {"topics": {name: description}, "sentiment": [...],
    "stars": (lowest, highest), "date": (first day, last day)}. Only topics that at least one opinion has are offered."""
    topics = con.execute("""SELECT t.topic, t.description FROM topics t
                            WHERE EXISTS (SELECT 1 FROM opinion_topics ot WHERE ot.topic = t.topic) ORDER BY t.topic""").fetchall()
    sentiments = [s for (s,) in con.execute("SELECT DISTINCT sentiment FROM opinions ORDER BY sentiment")]
    low, high = con.execute("SELECT min(stars), max(stars) FROM reviews").fetchone()
    first, last = con.execute("SELECT min(substr(date, 1, 10)), max(substr(date, 1, 10)) FROM reviews").fetchone()
    return {"topics": dict(topics), "sentiment": sentiments, "stars": (int(low), int(high)), "date": (first, last)}


def listed(options):
    """True when the topics are few enough to list in the prompt."""
    return len(options["topics"]) <= MAX_LISTED


def nearest_topics(con, embed, n=NEAREST_OPINIONS):
    """A function question -> the topics of the n opinions closest in meaning to it, the most common first.
    embed must be the model that made the stored opinion vectors."""
    ids, matrix = vectors_of(con)
    topics_of = {}
    for opinion_id, topic in con.execute("SELECT opinion_id, topic FROM opinion_topics"):
        topics_of.setdefault(opinion_id, []).append(topic)

    def topics(question):
        query = np.asarray(embed([question]), dtype=np.float32)[0]
        closest = np.argsort(-(matrix @ query), kind="stable")[:n]
        votes = Counter(t for i in closest for t in topics_of.get(ids[i], []))
        return [t for t, _ in votes.most_common()]
    return topics


def shortlist(question, options, embed, voted, k=SHORTLIST):
    """options with only the k topics most likely meant by the question: up to k // 2 from voted (a function question -> topics, most
    likely first, such as nearest_topics()), then the rest by how close each topic's "name: description" is to the question.
    Both are needed: in notebook 10 each one alone ranked some right topic low."""
    names = list(options["topics"])
    vectors = np.asarray(embed([question] + [f"{n}: {options['topics'][n]}" for n in names]), dtype=float)
    by_description = [names[i] for i in np.argsort(-(vectors[1:] @ vectors[0]), kind="stable")]
    by_vote = [t for t in voted(question) if t in options["topics"]][:k // 2]
    keep = set(list(dict.fromkeys(by_vote + by_description))[:k])
    return dict(options, topics={n: about for n, about in options["topics"].items() if n in keep})


def options_for(question, options, embed=None, voted=None):
    """The options to show for this question: all of them when the topic list is short, else shortlist()."""
    if listed(options):
        return options
    if embed is None or voted is None:
        raise ValueError(f"{len(options['topics'])} topics are too many to list: shortlisting needs embed and voted")
    return shortlist(question, options, embed, voted)


PLANNER_RULES_V1 = """You turn a question about customer reviews into search filters. The reviews are about one restaurant. A search then
finds the opinions that answer the question; the filters decide which opinions the search may look at.

Set a filter only when the question's own words ask for it. Leave a filter null when the question does not ask for it. A filter
that is not asked for hides opinions the answer needs.

For every filter you set, copy into "words" the exact words of the question that ask for it, unchanged.

The filters:
- topics: only opinions about one of these topics.
- sentiment: only opinions with one of these feelings.
- stars: only reviews with this many stars, from and to, both included. null on one side means no limit on that side.
- date: only reviews written on these days, from and to (YYYY-MM-DD), both included. null on one side means no limit on that side.

Reply with JSON only."""

# v2 adds one rule. A feeling filter on a "was it good or bad?" question keeps one side of the answer only: "Did a manager deal with
# complaints well?" got "positive" and kept 5 of 9 right opinions (notebook 10, section 8). The idea is the author's (a question
# like "was it ever raw?" asks whether, so it needs both sides); the wording is Claude's.
# Not used: tested in notebook 10, section 9, it gave fewer right opinions (1069 against 1099) and was applied wrongly (it removed
# the feeling filter from "Which menu item gets the most praise?"). Kept for the record.
PLANNER_RULES_V2 = PLANNER_RULES_V1.replace(
    "that is not asked for hides opinions the answer needs.\n",
    "that is not asked for hides opinions the answer needs.\n\n"
    "A feeling filter is only for a question that asks for opinions of one feeling, such as complaints or praise. When the question\n"
    "asks whether something was good or bad, or how it was, leave the feeling filter null: the answer needs both sides.\n")
PLANNER_RULES = PLANNER_RULES_V1                # the default


def _short_enough(options):
    if not listed(options):
        raise ValueError(f"{len(options['topics'])} topics are too many to list: use options_for() first")


def planner_system(options, today, rules=PLANNER_RULES):
    """The planner's prompt: the rules, then the values the database holds (options_for() of the question). today: the day the
    question is asked (YYYY-MM-DD), so words like "last year" can be turned into dates. rules: PLANNER_RULES (v1, the default) or
    PLANNER_RULES_V2 (tested in notebook 10, section 9, and not used)."""
    _short_enough(options)
    topics = "Topics (name: what it means):\n" + "\n".join(f"- {name}: {about}" for name, about in options["topics"].items())
    low, high = options["stars"]
    first, last = options["date"]
    return (f"{rules}\n\n{topics}\n\nFeelings: {', '.join(options['sentiment'])}\n"
            f"Stars: whole numbers from {low} to {high}\nReview days: from {first} to {last}\nToday: {today}")


def reply_schema(options):
    """The reply's shape for structured output: each of the 4 filters is null or {values or from/to, words}.
    The topics and the feelings may only be values the database holds (options_for() of the question)."""
    _short_enough(options)
    words = {"type": "string", "description": "the exact words of the question that ask for this filter"}

    def nullable(properties):
        return {"anyOf": [{"type": "object", "additionalProperties": False, "required": list(properties),
                           "properties": properties}, {"type": "null"}]}

    topic = {"type": "string", "enum": list(options["topics"])}
    properties = {
        "topics": nullable({"values": {"type": "array", "items": topic}, "words": words}),
        "sentiment": nullable({"values": {"type": "array", "items": {"type": "string", "enum": list(options["sentiment"])}},
                               "words": words}),
        "stars": nullable({"from": {"type": ["integer", "null"]}, "to": {"type": ["integer", "null"]}, "words": words}),
        "date": nullable({"from": {"type": ["string", "null"]}, "to": {"type": ["string", "null"]}, "words": words}),
    }
    return {"name": "search_filters", "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}}


def simple(text):
    """Lower case, one kind of quote mark and single spaces, so copied words can be found in the question."""
    text = str(text).lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def in_question(words, question):
    """True when the copied words are in the question (case, spaces, quote marks and outer punctuation ignored)."""
    words = simple(words).strip(" .,;:!?\"'")
    return bool(words) and words in simple(question)


def _day(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not a day")
    return date.fromisoformat(value).isoformat()


def _star(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise ValueError(f"{value!r} is not a whole number")
    return int(value)


def check_plan(reply, question, options):
    """(filters, words, problems). filters: the checked filter for search_filters.py; words: for each filter kept, the words of the
    question that asked for it; problems: what was dropped and why. A filter is dropped when its words are not in the question, when
    it holds no usable value, or when a value is not in the database (topics, feelings) or outside it (stars). Dates outside the
    reviews are kept: the search then finds nothing, which is the right answer for them.
    options: the options the model was shown (options_for() of the question)."""
    if not isinstance(reply, dict):
        return {}, {}, [f"the reply is not a JSON object: {reply!r}"[:200]]
    filters, words, problems = {}, {}, []
    for key in set(reply) - set(FILTERS):
        problems.append(f"unknown filter {key!r} dropped")
    for key in FILTERS:
        entry = reply.get(key)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            problems.append(f"{key}: not an object, dropped")
            continue
        said = entry.get("words")
        if not isinstance(said, str) or not in_question(said, question):
            problems.append(f"{key}: the words {said!r} are not in the question, dropped")
            continue
        try:
            value = _value(key, entry, options, problems)
        except (TypeError, ValueError) as e:
            problems.append(f"{key}: {e}, dropped")
            continue
        if value is not None:
            filters[key], words[key] = value, said
    try:
        filters = search_filters.check(filters)
    except ValueError as e:
        return {}, {}, problems + [f"the filter does not pass search_filters.check ({e}), all dropped"]
    return filters, {k: w for k, w in words.items() if k in filters}, problems


def _value(key, entry, options, problems):
    """One filter's value, checked; None when nothing usable is left."""
    if key in ("topics", "sentiment"):
        values = entry.get("values")
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError(f"values must be a list of text, got {values!r}")
        known = {v.lower(): v for v in options[key]}
        unknown = [v for v in values if v.lower() not in known]
        if unknown:
            problems.append(f"{key}: {unknown} not in the database, left out")
        kept = list(dict.fromkeys(known[v.lower()] for v in values if v.lower() in known))
        return kept or None
    if key == "stars":
        low, high = _star(entry.get("from")), _star(entry.get("to"))
        lowest, highest = options["stars"]
        for v in (low, high):
            if v is not None and not lowest <= v <= highest:
                raise ValueError(f"{v} is outside {lowest} to {highest} stars")
    else:
        low, high = _day(entry.get("from")), _day(entry.get("to"))
    if low is None and high is None:
        return None
    if low is not None and high is not None and low > high:
        raise ValueError(f"'from' ({low}) is after 'to' ({high})")
    return (low, high)


def widen(con, filters, enough=ANSWER_K):
    """(filters, note). If the filter leaves fewer than `enough` opinions, the topic filter is dropped; date, stars and feeling stay.
    `enough` is ANSWER_K, the number of opinions the answer step reads (chosen in notebook 09: 20 against 10).
    Why: a topic can be narrower than the question. "Was the delivery late?" got the topic Delivery & takeout, which left 4 opinions,
    while other late deliveries are filed under other topics (notebook 10, section 7). Little is lost by dropping it: the search
    without the topic still sees those few opinions. Date and star filters are kept: they gave the biggest gains (notebook 10).
    note: None, or why the topic filter was dropped."""
    if "topics" not in filters:
        return filters, None
    left = len(filtered_ids(con, filters))
    if left >= enough:
        return filters, None
    rest = {key: value for key, value in filters.items() if key != "topics"}
    return rest, f"topic filter {filters['topics']} dropped: {left} opinions pass the filter, the answer step reads {enough}"


PLANNER_MAX_TOKENS = 4000                   # the output limit, thinking included (notebook 10, section 4)


def ask_planner(client, question, system, schema):
    """(reply, problems): one planner call with the default settings. system: planner_system(); schema: reply_schema()."""
    from kfc_absa.llm import chat_json
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    reply, _, problems = chat_json(client, PLANNER_MODEL, msgs, provider=PLANNER_PROVIDER, reasoning=PLANNER_REASONING,
                                   max_tokens=PLANNER_MAX_TOKENS, tries=1, schema=schema)
    return reply, problems


def planner_settings(system, schema):
    """The settings id for the planner's cache: everything that shapes the reply. The prompt holds the topics from the database and
    today's date, so new topics or a new day give new keys (a question like "last year" depends on the day)."""
    return settings_id(PLANNER_MODEL, PLANNER_PROVIDER, PLANNER_REASONING, PLANNER_MAX_TOKENS, system, schema)
