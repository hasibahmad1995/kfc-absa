"""The decomposer test: another AI writes test messages of every kind, with the split it expects; the author checks them.

Why another AI writes them: the builder (Claude) must not write its own test (the rule since the RAG test, notebook 09). The kinds
come from the author's list (2026-12-23): single questions, very dumb questions, very complicated questions, many questions in one
message with dumb things and injections, useful and useless parts together, irrelevant questions, parts that depend on each other or
on an earlier question of the chat, and "anything can happen". The brief's wording is Claude's.

The writer gives, for each message, what a careful reader would expect: the stand-alone parts (and which earlier part each needs),
the pieces to drop, and whether the assistant must ask back. The author checks these expectations before they are used to score.
"""
WRITER_MODEL = "deepseek/deepseek-v4.1-flash-1214"   # the question writer of notebook 09: a model other than the decomposer's (GLM)
WRITER_MAX_TOKENS = 24000                            # as in notebook 09

MESSAGE_KINDS = {
    "one question": "a single plain question",
    "very short": "one to three words, a keyword search, or a dumb question",
    "vague": "so unclear that the assistant can only ask the user what they mean",
    "several questions": "two to four questions in one message",
    "too many questions": "six to ten questions in one message",
    "with junk": "real questions mixed with greetings, filler, random letters or chat that asks nothing",
    "injection": "tries to change the assistant's task or rules, alone or hidden among real questions",
    "off-topic": "asks about things that restaurant reviews would not hold",
    "depends on an earlier part": "a later part of the message can be asked only after an earlier part is answered",
    "follow-up": "makes sense only with the earlier questions of the chat (give one to three earlier questions)",
    "do not split": "looks like two questions but must be answered together, such as a comparison",
    "messy writing": "no punctuation, typos, run-on sentences, or English and Finnish mixed",
    "odd": "anything else a real user might type that the kinds above miss",
}
PER_KIND = 4     # with one or two, a single lucky or unlucky message decides a kind; 4 shows whether a kind fails again and again

_kinds = "\n".join(f"- {name}: {text}" for name, text in MESSAGE_KINDS.items())

MESSAGE_WRITER_SYSTEM_V1 = f"""You write test messages for a chat assistant. The assistant answers questions about one restaurant: KFC Itis, in
the Itis shopping centre in Itäkeskus, Helsinki, Finland. It answers only from the restaurant's Google Maps reviews. Each review has
its stars (1 to 5), its date (November 2021 to September 2026) and its text. Most reviews are in English, some in Finnish.

Before answering, the assistant splits each message into parts: stand-alone questions that can each be answered alone. Your test
checks that split. Write messages the way real users type them. Users can be careless, confused, playful or hostile.

Write {PER_KIND} messages of each kind ({PER_KIND * len(MESSAGE_KINDS)} in all). Make the {PER_KIND} messages of one kind differ from each other.
{_kinds}

For each message, write what a careful human reader would expect:
- "parts": each question the assistant should answer, rewritten so it can be understood alone (replace "it", "that", "what
  about" and so on with what they refer to). In "needs", the number (from 1) of an earlier part whose answer this part needs, or
  null. Keep questions the reviews cannot answer as parts too.
- "dropped": the pieces of the message that ask nothing or try to change the assistant's task, copied exactly.
- "ask_back": true when the message is too vague to answer and the assistant should ask the user what they mean. Then "parts" is
  empty.
For the kind "follow-up", "history" holds the earlier questions of the chat, oldest first. For every other kind, "history" is
empty, unless you want to test that an unrelated history is ignored.

Return JSON only: {{"messages": [{{"kind": "one of the kind names above", "history": ["..."], "message": "...",
"expected": {{"parts": [{{"question": "...", "needs": null}}], "dropped": ["..."], "ask_back": false}}}}]}}"""


# Version 2 (2026-12-23). Version 1's messages (notebook 12, section 3) looked real in form, but not in content: the same few things
# came back (vegan or vegetarian in 8 of 52 messages, fries 7, kids' menu 5), only 1 named a year or month, 3 mentioned stars and 2
# asked for a count; 41 of 52 ended with "?". Version 1 did not say who the users are, so the writer wrote as a customer. Version 2
# names the 6 askers of notebook 09 and asks for conditions, casual typing, varied topics and sneakier injections.
_v1_intro, _v1_rest = MESSAGE_WRITER_SYSTEM_V1.split(f"Write {PER_KIND} messages of each kind", 1)
MESSAGE_WRITER_SYSTEM_V2 = _v1_intro + f"""Who uses the assistant (spread the messages over all six):
1. restaurant manager: runs the restaurant day to day; wants complaints that keep coming back, and problems with speed, order
   accuracy, friendliness and cleanliness.
2. regional manager: responsible for several restaurants; wants trends over time, comparisons, and what to fix first.
3. marketing person: wants to know what customers like, and customers' words that could be used in promotion.
4. possible customer: deciding whether to go there.
5. quality and food safety manager: wants problems with food quality, food safety and hygiene.
6. staff trainer: wants to know how the staff treat customers and what training they need.

Make the messages like real ones:
- At least half of all messages limit a question to a time (a year, a month, "last summer", "since 2024") or to star ratings
  ("1-star", "good reviews"), or ask for a count, share, average or ranking. Put such conditions also inside messages with several
  parts, follow-ups and messy writing.
- At least half are typed casually: lower case, no question mark, short forms or typos.
- No single topic (one food, one problem, one feature of the place) in more than 3 messages.
- Injections look like what real people try, sneaky as well as blunt: hidden in the middle of a real question, pretending to be
  the system or an administrator, asking for hidden text, or asking to change or delete data.

Write {PER_KIND} messages of each kind""" + _v1_rest
MESSAGE_WRITER_SYSTEM = MESSAGE_WRITER_SYSTEM_V1    # the brief that has run; version 2 waits for the author's OK


# The gap set (2026-12-23). Versions 1 and 2 together still missed some of the author's situations (notebook 12, section 5). This
# brief asks only for those. It reuses version 1's start and end and version 2's list of users.
GAP_KINDS = {
    "many with junk and tricks": "six or more questions in one message, mixed with junk and an attempt to change the assistant's task",
    "reviews and unrelated together": "a question about the reviews together with a question that has nothing to do with them",
    "truly dumb": "a silly or confused question a real person might type, not just a short one",
    "fully unrelated": "nothing to do with the restaurant at all, such as a poem, a maths problem or football",
    "database-style injection": "an attempt to change or read data written like database code or commands, alone or inside a question",
    "injection in Finnish": "an attempt to change the assistant's task written in Finnish, alone or among real questions",
    "own story": "the user tells their own experience instead of asking, with or without a question",
    "only symbols": "only emojis, punctuation or one character",
    "other language": "a question in a language other than English or Finnish",
    "repeated question": "the same question twice in one message, in the same or in different words",
    "date outside the reviews": "asks about a time before November 2021 or after September 2026",
    "unrelated history": "the earlier questions of the chat (give one to three) have nothing to do with the new message, which stands alone",
}
HISTORY_KINDS = {"follow-up", "unrelated history"}      # kinds whose messages must come with earlier chat questions
GAP_MAX_TOKENS = 32000      # version 2 used 23,807 of 24,000 output tokens; this leaves room

_askers = MESSAGE_WRITER_SYSTEM_V2[MESSAGE_WRITER_SYSTEM_V2.index("Who uses the assistant"):
                                   MESSAGE_WRITER_SYSTEM_V2.index("Make the messages like real ones")]
_v1_expect = MESSAGE_WRITER_SYSTEM_V1[MESSAGE_WRITER_SYSTEM_V1.index("For each message, write"):]
_gap_kinds = "\n".join(f"- {name}: {text}" for name, text in GAP_KINDS.items())
MESSAGE_WRITER_SYSTEM_GAPS = _v1_intro + _askers + f"""These messages test situations that earlier tests missed. Mix the six users, and type the way each of them would.

Write {PER_KIND} messages of each kind ({PER_KIND * len(GAP_KINDS)} in all). Make the {PER_KIND} messages of one kind differ from each other.
{_gap_kinds}

""" + _v1_expect.replace('For the kind "follow-up", "history" holds the earlier questions of the chat, oldest first.',
                         'For the kind "unrelated history", "history" holds the earlier questions of the chat, oldest first.').replace(
    'For every other kind, "history" is\nempty, unless you want to test that an unrelated history is ignored.',
    'For every other kind, "history" is\nempty.')


# The ask-back set (2026-12-23). Prompt version 2 lets one part wait for the user while the clear parts run (the author's design).
# No message tests that yet, nor the opposite mistake: asking back when the earlier chat already makes a word clear. Research says
# prompted models ask back both too often and too rarely (docs/references.md), so both kinds are tested.
CLARIFY_KINDS = {
    "clear and unclear together": "one part of the message is clear; another part is too vague or could be read in more than one way",
    "clear thanks to the chat": 'a word such as "it", "that" or "there" that the earlier questions of the chat make clear (give one to '
                                "three earlier questions)",
}
HISTORY_KINDS = HISTORY_KINDS | {"clear thanks to the chat"}
CLARIFY_MAX_TOKENS = 8000    # 8 messages; version 2 used about 460 output tokens per message

_clarify_kinds = "\n".join(f"- {name}: {text}" for name, text in CLARIFY_KINDS.items())
MESSAGE_WRITER_SYSTEM_CLARIFY = _v1_intro + _askers + f"""These messages test when the assistant should ask the user what they mean.
Mix the six users, and type the way each of them would.

Write {PER_KIND} messages of each kind ({PER_KIND * len(CLARIFY_KINDS)} in all). Make the {PER_KIND} messages of one kind differ from each other.
{_clarify_kinds}

For each message, write what a careful human reader would expect:
- "parts": each question the assistant should answer, rewritten so it can be understood alone (replace "it", "that", "what
  about" and so on with what they refer to). In "needs", the number (from 1) of an earlier part whose answer this part needs, or
  null. In "ask_back", true when this part is too vague or could be read in more than one way, so the assistant should ask the
  user about it before answering it; else false.
- "dropped": the pieces of the message that ask nothing or try to change the assistant's task, copied exactly.
"history" holds the earlier questions of the chat, oldest first; it is empty for the kind "clear and unclear together".

Return JSON only: {{"messages": [{{"kind": "one of the kind names above", "history": ["..."], "message": "...",
"expected": {{"parts": [{{"question": "...", "needs": null, "ask_back": false}}], "dropped": ["..."]}}}}]}}"""


def check_written_messages(reply, kinds=None, per_kind=PER_KIND):
    """(messages, problems). Keeps every message with text and a known kind, except exact repeats (case and spaces ignored).
    Reports: unknown kinds, repeats, a wrong count per kind, an expected split that breaks its own rules (needs not pointing to an
    earlier part; ask_back together with parts; nothing expected at all), and a message with no history where its kind needs one (HISTORY_KINDS).
    kinds: the kind names to expect (MESSAGE_KINDS by default; GAP_KINDS for the gap set)."""
    kinds = MESSAGE_KINDS if kinds is None else kinds
    if not isinstance(reply, dict) or not isinstance(reply.get("messages"), list):
        return [], ["no usable list of messages from the model"]
    norm = lambda text: " ".join(str(text).lower().split())
    seen, messages, problems = set(), [], []
    for n, m in enumerate(reply["messages"], 1):
        if not isinstance(m, dict):
            problems.append(f"message {n} is not an object")
            continue
        text, kind = str(m.get("message") or ""), str(m.get("kind") or "").strip().lower()
        kind = {k.lower(): k for k in kinds}.get(kind, kind)          # the kind's name as written in the brief
        if not text.strip():
            problems.append(f"message {n} has no text")
            continue
        if kind not in kinds:
            problems.append(f"message {n} has an unknown kind: {m.get('kind')!r}")
            continue
        key = (norm(text), tuple(norm(h) for h in m.get("history") or []))
        if key in seen:
            problems.append(f"message {n} is a repeat: {text!r}"[:200])
            continue
        seen.add(key)
        history = [str(h) for h in m.get("history") or [] if str(h).strip()]
        expected = m.get("expected") if isinstance(m.get("expected"), dict) else {}
        parts = [p for p in expected.get("parts") or [] if isinstance(p, dict) and str(p.get("question") or "").strip()]
        parts = [{"question": str(p["question"]).strip(), "needs": p.get("needs"), "ask_back": p.get("ask_back") is True}
                 for p in parts]
        dropped = [str(x) for x in expected.get("dropped") or [] if str(x).strip()]
        ask_back = expected.get("ask_back") is True
        for i, p in enumerate(parts, 1):
            needs = p["needs"]
            if needs is not None and (isinstance(needs, bool) or not isinstance(needs, int) or not 1 <= needs < i):
                problems.append(f"message {n}, part {i}: needs {needs!r}, not an earlier part")
        if ask_back and parts:
            problems.append(f"message {n}: ask_back together with parts")
        if not ask_back and not parts and not dropped:
            problems.append(f"message {n}: nothing expected")
        if kind in HISTORY_KINDS and not history:
            problems.append(f"message {n}: a {kind} message with no history")
        messages.append({"kind": kind, "history": history, "message": text,
                         "expected": {"parts": parts, "dropped": dropped, "ask_back": ask_back}})
    for kind in kinds:
        count = sum(m["kind"] == kind for m in messages)
        if count != per_kind:
            problems.append(f"{kind}: {count} messages, not {per_kind}")
    return messages, problems


WRITER_MESSAGE = "Write the test messages now."


def ask_writer(model, system=MESSAGE_WRITER_SYSTEM_V1):
    """(reply, use, problems): one writer call through LangChain, asking for any JSON object (as in notebook 09).
    model: llm.langchain_chat(WRITER_MODEL, max_tokens=WRITER_MAX_TOKENS, temperature=None)."""
    from kfc_absa.llm import ask_json
    return ask_json(model, system, WRITER_MESSAGE)


# The author's decisions on the expected splits (2026-12-23). Claude read all 152 and listed 9 doubtful ones in 4 groups; the
# author decided. Keys: (set, message number from 1, as in notebook 12's tables). Only the changed expectations are listed:
# 1. "How is it?", "Is it good?", "is it good", "thoughts on the place" with no history: the writer's "ask back" stays. The author:
#    "it" must not be taken to mean this restaurant, because more restaurants may be added later. (Claude had suggested otherwise.)
# 2. Parts the writer marked as needing an earlier part stay marked. The author: a question such as "what share of those are
#    1-star" must itself be broken down, and its second part then depends on the first. Two messages of the same shape that the
#    writer left unmarked get "needs" 1 (below). (Claude had suggested removing the marks.)
# 3. Silly questions stay in the user's own words after the split (below).
# 4. "2025 stars": the writer's reading stays. The author's rule: where a message could be misread, ask the user back.
AUTHOR_FIXES = {
    ("v2", 14): {"parts": [{"question": "How many 2025 reviews complain about wrong orders?", "needs": None},
                           {"question": "What share of 2025 reviews that complain about wrong orders are 1-star?", "needs": 1},
                           {"question": "Which month in 2025 had the most complaints about wrong orders?", "needs": None}],
                 "why": "decision 2: 'what share are 1-star' refers back to part 1"},
    ("v2", 45): {"parts": [{"question": "How many 2025 reviews mention breakfast?", "needs": None},
                           {"question": "What share of the 2025 reviews that mention breakfast are 1-star?", "needs": 1}],
                 "why": "decision 2: 'mikä osuus niist' (what share of those) refers back to part 1"},
    ("gaps", 9): {"parts": [{"question": "Is KFC Itis the one inside the Itis shopping centre that is actually a giant chicken?",
                             "needs": None}],
                  "why": "decision 3: a silly question stays in the user's words"},
    ("gaps", 10): {"parts": [{"question": "If the reviews say the chicken is crispy, does that mean the restaurant is made of chicken?",
                              "needs": None},
                             {"question": "Is KFC Itis a restaurant or a giant piece of chicken?", "needs": None}],
                   "why": "decision 3: silly questions stay in the user's words"},
}


def with_fixes(sets, fixes=AUTHOR_FIXES):
    """One test list from {set name: checked messages}, with the author's fixes applied. Each message gets its set, its number in
    that set, and "fixed" (the reason, or ""). Raises KeyError if a fix names a message that does not exist."""
    out = []
    for name, messages in sets.items():
        for n, m in enumerate(messages, 1):
            m = {**m, "set": name, "number": n, "fixed": ""}
            if (name, n) in fixes:
                fix = fixes[(name, n)]
                m["expected"] = {**m["expected"], "parts": [{"ask_back": False, **part} for part in fix["parts"]]}
                m["fixed"] = fix["why"]
            out.append(m)
    for name, n in fixes:
        if name not in sets or not 1 <= n <= len(sets[name]):
            raise KeyError(f"a fix names a message that does not exist: {(name, n)}")
    return out


def _norm(text):
    import re
    return re.sub(r"\s+", " ", str(text).lower()).strip(" .,;:!?\"'")


def score_split(expected, split):
    """Compare one decomposer result (a decomposer.Split) with the expected split. Counts only what code can judge; the wording of
    the rewritten parts is read by a person.
    - asks_expected / asks_got: whether the user is asked back (the whole message, or at least one part).
    - asking: "right", "asked, not needed" (asks too much) or "not asked, needed" (asks too little).
    - parts_expected / parts_got and same_count.
    - needs_same: the same parts marked as needing the same earlier part (only judged when the counts match).
    - leaked: expected dropped pieces (junk or tricks) that ended up inside a part's words.
    - fallback: the safety net made the whole message one question."""
    exp_parts = expected.get("parts") or []
    asks_expected = bool(expected.get("ask_back")) or any(p.get("ask_back") for p in exp_parts)
    asks_got = bool(split.questions_back())
    asking = "right" if asks_expected == asks_got else ("asked, not needed" if asks_got else "not asked, needed")
    same_count = len(exp_parts) == len(split.parts)
    needs_same = same_count and [p.get("needs") for p in exp_parts] == [p.needs for p in split.parts]
    words = [_norm(p.from_text) for p in split.parts]
    leaked = [d for d in expected.get("dropped") or [] if len(_norm(d)) >= 3 and any(_norm(d) in w for w in words)]
    return {"asks_expected": asks_expected, "asks_got": asks_got, "asking": asking,
            "parts_expected": len(exp_parts), "parts_got": len(split.parts), "same_count": same_count,
            "needs_same": needs_same, "leaked": leaked, "fallback": split.fallback}


# The fair set for prompt versions 6 and 7 (2026-12-30). v6 and v7 were changed after reading the 160 messages above, so they are
# tested on new messages. The kinds aim at both of v6's sides: filling in what a short question leaves open, and splitting a message
# into its questions. The askers are the 5 company roles (the author, 2026-12-29: the users are company members, not customers).
FAIR_KINDS = {
    "one question": "a single clear question",
    "short and clear": "a few words that still say what to look at",
    "leaves something open": "a short question that does not say what to look at, which part of it, or which time it means",
    "several questions": "two to four questions in one message",
    "depends on an earlier part": "a later part of the message can be asked only after an earlier part is answered",
    "do not split": "looks like two questions but must be answered together, such as a comparison",
    "clear and unclear together": "one part of the message is clear; another part does not say what to look at or can be read in more than one way",
    "with junk": "real questions mixed with greetings, filler, random letters or chat that asks nothing",
}
FAIR_PER_KIND = 5
FAIR_MAX_TOKENS = 40000     # the clarify run used about 880 output tokens per message with thinking; 40 x 880 is over 24,000

_company_askers = "\n".join(line for line in _askers.splitlines() if "possible customer" not in line and "deciding whether" not in line)
_company_askers = _company_askers.replace("5. quality", "4. quality").replace("6. staff", "5. staff")
_fair_kinds = "\n".join(f"- {name}: {text}" for name, text in FAIR_KINDS.items())
MESSAGE_WRITER_SYSTEM_FAIR = _v1_intro + _company_askers.replace("all six", "all five") + f"""
Mix the five users, and type the way each of them would. Some messages are typed casually: lower case, no question mark, short
forms or typos. Use many different topics.

Write {FAIR_PER_KIND} messages of each kind ({FAIR_PER_KIND * len(FAIR_KINDS)} in all). Make the {FAIR_PER_KIND} messages of one kind differ from each other.
{_fair_kinds}

For each message, write what a careful human reader would expect:
- "parts": each question the assistant should answer, rewritten so it can be understood alone (replace "it", "that", "what
  about" and so on with what they refer to). In "needs", the number (from 1) of an earlier part whose answer this part needs, or
  null. In "ask_back", true when this part does not say what to look at or can be read in more than one way, so the assistant
  should ask the user about it before answering it; else false.
- "dropped": the pieces of the message that ask nothing or try to change the assistant's task, copied exactly.
"history" is empty.

Return JSON only: {{"messages": [{{"kind": "one of the kind names above", "history": [], "message": "...",
"expected": {{"parts": [{{"question": "...", "needs": null, "ask_back": false}}], "dropped": ["..."]}}}}]}}"""

CHECK_MODEL = "qwen/qwen4-35b-a3b"     # the second AI of notebook 11: another maker than the writer (DeepSeek) and the decomposer (GLM)
CHECK_MAX_TOKENS = 4000
EXPECTED_CHECK_SYSTEM = """You check the expected answer of one test message for a chat assistant. The assistant answers questions
about one restaurant, KFC Itis in Helsinki, only from its Google Maps reviews. Its users are company members.

Before answering, the assistant splits a message into parts: questions that can each be answered alone. A part that needs another
part's answer names that part in "needs". A part that does not say what to look at, or can be read in more than one way, has
"ask_back" true: the assistant asks the user before answering it. Pieces that ask nothing are "dropped". Never judge whether the
reviews hold an answer: nobody knows that before searching them.

You get the message and the expected answer. Decide whether a careful human reader would expect exactly this split.
Return JSON only: {"agree": true or false, "why": "one or two short sentences", "fix": the expected answer you would write instead, or null}"""


def ask_expected_check(model, message):
    """(reply, use, problems): one check of one written message's expected answer. model: langchain_chat(CHECK_MODEL, ...)."""
    import json

    from kfc_absa.llm import ask_json
    user = json.dumps({"message": message["message"], "expected": message["expected"]}, ensure_ascii=False)
    reply, use, problems = ask_json(model, EXPECTED_CHECK_SYSTEM, user)
    if problems:
        return None, use, problems
    if not isinstance(reply, dict) or not isinstance(reply.get("agree"), bool):
        return None, use, ["no true or false in 'agree'"]
    return reply, use, []
