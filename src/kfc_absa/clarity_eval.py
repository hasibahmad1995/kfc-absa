"""Training and test questions for the clarity classifier (notebook 13, section 7).

The author's design (2026-12-23): a classifier tells a clear question from a vague one, trained on questions that imitate real ones,
written without showing any real review. Whether "not present" (clear, but the reviews do not talk about it) is its own group is
decided by measurement: both versions are trained and tested (the author's call). The builder (Claude) must not write its own test
data, so DeepSeek writes the questions and the author checks them. The prompt's wording is Claude's; the kinds are defined by meaning
only, with no example words (the author's rule, 2026-12-23).

One call per user type (six calls), each writing all three kinds, so that the model writes them side by side on the same topics:
the classifier must then learn what makes a question vague, not which topics vague questions are about.
"""
import re

from kfc_absa.decomposer_eval import MESSAGE_WRITER_SYSTEM_V2, WRITER_MODEL  # noqa: F401  (WRITER_MODEL: the question writer)

QUESTION_KINDS_V1 = {
    "clear": "asks one thing about the restaurant that customers write about in reviews; a reader of the reviews could answer it "
             "without asking what the user means",
    "not present": "just as clear, but about something customers rarely or never write about in reviews, or that only the "
                   "restaurant itself would know",
    "vague": "a reader could take it in two or more different ways, or cannot tell what it is about, and the reviews would answer "
             "each reading differently; the assistant has to ask the user what they mean first",
}
# Version 2 (2026-12-23): the author's line between clear and vague, set after reading version 1's questions. Version 1 called
# broad questions vague ("how is the service", "how's the chicken"); the author: they are clear, because the reviews can answer them
# as they are. Vague only when the reader cannot tell what the question is about. The author's cases: "is it good" (no earlier chat)
# vague, "Is this place good?" clear, "how's the vibe" vague, "is the temperature okay" vague (food or room). The cases are not put
# in the prompt (no example words, the author's rule); the prompt states the line by meaning. All of the author's labels:
# data/labels/clarity_author_labels.yaml (22 questions, 12 more given after the first 10 to sharpen the line: for example "what's the
# biggest issue" and "what do families say" are vague, since they never say what topic they are about).
QUESTION_KINDS = {
    "clear": "names what it asks about, and the reviews could answer it as it is, even when it is broad and the answer has to sum "
             "up many reviews, or is a count or a share",
    "not present": "just as clear, but about something customers rarely or never write about in reviews, or that only the "
                   "restaurant itself would know; mix both",
    "vague": "the reader cannot tell what it asks about, so the assistant has to ask the user what they mean first: it never "
             "says what topic it is about, or a word points to something the question never names, or a word has no settled "
             "meaning here, or it can be about two different things that need different answers. A question is not vague just "
             "because it is broad or loosely worded",
}
PER_KIND = 15                  # per user type and kind: 5 x 3 x 15 = 225 questions (version 2), 75 per kind; half train, half test
QUESTION_MAX_TOKENS = 16000    # one call writes 45 short questions; the scenario writer used 395 output tokens per (longer) scenario

_data = MESSAGE_WRITER_SYSTEM_V2[MESSAGE_WRITER_SYSTEM_V2.index("The assistant answers questions about one restaurant"):
                                 MESSAGE_WRITER_SYSTEM_V2.index("Before answering")].strip()
_askers_block = MESSAGE_WRITER_SYSTEM_V2[MESSAGE_WRITER_SYSTEM_V2.index("Who uses the assistant"):
                                         MESSAGE_WRITER_SYSTEM_V2.index("Make the messages like real ones")]
_askers_list_v1 = _askers_block.split("\n", 1)[1].strip()
ASKERS_V1 = re.findall(r"^\d+\. ([^:]+):", _askers_list_v1, re.M)
# Version 2 (2026-12-23): the users are company members only (the author: "no customer asking questions are allowed"), so the
# possible customer is left out. The other five keep their descriptions; the list is numbered again.
_kept = [line for line in re.split(r"\n(?=\d+\. )", _askers_list_v1) if not line.split(". ", 1)[1].startswith("possible customer")]
_askers_list = "\n".join(f"{n}. {line.split('. ', 1)[1]}" for n, line in enumerate(_kept, 1))
ASKERS = re.findall(r"^\d+\. ([^:]+):", _askers_list, re.M)


def _writer_system(kinds, count_line, askers_list):
    listed = "\n".join(f"- {name}: {text}." for name, text in kinds.items())
    return f"""You write test questions for a chat assistant. {_data}

The assistant first checks whether a question is clear. A clear question is searched and answered. For a vague question, the
assistant first asks the user what they mean. Your questions train and test that check.

Who uses the assistant:
{askers_list}

You write the questions of one of these users; the message names which one. {count_line}
{listed}

Make the questions like real ones:
- Each question asks one thing.
- Spread the three kinds over the same topics, so that the topic alone does not tell the kinds apart.
- Vary the length in every kind: a clear question can be very short, and a vague one can be long.
- At least half are typed casually: lower case, no question mark, short forms or typos. A few are in Finnish.
- Some limit the question to a time or to star ratings, or ask for a count, share or ranking.
- No two questions alike.

For each question, write "kind", "question", and "why": one short sentence on why it is of that kind.
Return JSON only: {{"questions": [{{"kind": "clear", "question": "...", "why": "..."}}]}}"""


QUESTION_WRITER_SYSTEM_V1 = _writer_system(QUESTION_KINDS_V1, f"Write {PER_KIND} questions of each kind:", _askers_list_v1)
# Version 2 also states the total: in version 1, 3 of 6 calls wrote 5 per kind instead of 15.
QUESTION_WRITER_SYSTEM = _writer_system(
    QUESTION_KINDS, f"Write {PER_KIND} questions of each kind, {PER_KIND * 3} in all:", _askers_list)


def question_writer_message(asker):
    return f"Write the questions of the {asker}."


def check_questions(reply, asker, seen=None):
    """(questions, problems). Keeps every question with a known kind and some text, except repeats (also of questions in `seen`, a
    set of normalised texts, which it updates). Reports unknown kinds, repeats and a wrong count per kind."""
    if not isinstance(reply, dict) or not isinstance(reply.get("questions"), list):
        return [], [f"{asker}: no usable list of questions from the model"]
    seen = set() if seen is None else seen
    norm = lambda text: " ".join(str(text).lower().split())
    out, problems = [], []
    for n, q in enumerate(reply["questions"], 1):
        if not isinstance(q, dict):
            problems.append(f"{asker}, question {n} is not an object")
            continue
        kind = str(q.get("kind") or "").strip().lower()
        text = str(q.get("question") or "").strip()
        if kind not in QUESTION_KINDS:
            problems.append(f"{asker}, question {n} has an unknown kind: {q.get('kind')!r}")
            continue
        if not text:
            problems.append(f"{asker}, question {n} has no text")
            continue
        if norm(text) in seen:
            problems.append(f"{asker}, question {n} is a repeat: {text!r}"[:200])
            continue
        seen.add(norm(text))
        out.append({"asker": asker, "kind": kind, "question": text, "why": str(q.get("why") or "").strip()})
    for kind in QUESTION_KINDS:
        count = sum(q["kind"] == kind for q in out)
        if count != PER_KIND:
            problems.append(f"{asker}: {count} questions of kind {kind!r}, not {PER_KIND}")
    return out, problems


def ask_question_writer(model, asker, system=None):
    """(reply, use, problems): one writer call, any JSON object (as ask_back_eval). model: llm.langchain_chat(WRITER_MODEL,
    max_tokens=QUESTION_MAX_TOKENS, temperature=None)."""
    from kfc_absa.llm import ask_json
    return ask_json(model, system or QUESTION_WRITER_SYSTEM, question_writer_message(asker))
