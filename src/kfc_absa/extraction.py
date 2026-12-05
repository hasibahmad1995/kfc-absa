"""Opinion extraction: one model call per review breaks it into standalone opinions with exact quotes, sentiment and topics.

The prompt is prompts.OPINIONS_V14. The made-up example reviews (data/labels/fewshot_v14.json) go in as earlier chat turns.
"""
import json
import re
from pathlib import Path

import pandas as pd

from kfc_absa.llm import chat_json

# The model and settings of the final run (notebook 02).
MODEL = "z-ai/glm-5.3-flash"
PROVIDER = "z-ai"
THINKING = {"enabled": True}          # normal thinking
MAX_OUT = 32000                       # cap on answer length (thinking included), so one call cannot run away

OPINION_FIELDS = ("why", "evidence", "opinion", "sentiment", "aspects", "sub_aspect")
WISH_FIELDS = ("why", "evidence", "wish", "aspects", "sub_aspect")


def load_examples(path):
    """The topic list and the made-up example reviews. Checks that every example quote is copied word for word."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for ex in data["examples"]:
        quotes = [q for x in ex["opinions"] + ex["wishes"] for q in x["evidence"]] + [s["quote"] for s in ex["skipped"]]
        missing = [q for q in quotes if q not in ex["text"]]
        if missing:
            raise ValueError(f"example {ex['id']}: quotes not in its text: {missing}")
    return data["master_aspects"], data["examples"]


def user_message(stars, text):
    return f"Stars: {int(stars)}\n\nReview: {text}"


def example_turns(examples):
    """Each example as (user message, the answer we want)."""
    def answer(ex):
        return {"opinions": [{k: x[k] for k in OPINION_FIELDS} for x in ex["opinions"]],
                "wishes": [{k: x[k] for k in WISH_FIELDS} for x in ex["wishes"]],
                "skipped": [{k: x[k] for k in ("quote", "why")} for x in ex["skipped"]]}
    return [(user_message(ex["stars"], ex["text"]), answer(ex)) for ex in examples]


def messages(system, turns, stars, text):
    out = [{"role": "system", "content": system}]
    for user, answer in turns:
        out += [{"role": "user", "content": user}, {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]
    out.append({"role": "user", "content": user_message(stars, text)})
    return out


def extract(client, msgs):
    """One review. Returns ({"answer", "usage"} or None, problems)."""
    answer, use, problems = chat_json(client, MODEL, msgs, provider=PROVIDER, reasoning=THINKING, max_tokens=MAX_OUT)
    return (None if answer is None else {"answer": answer, "usage": use}), problems


def to_tables(answers, review_ids):
    """Saved answers -> three tables: opinions (with their number n inside the review), wishes and skipped parts."""
    rows, wish_rows, skip_rows = [], [], []
    for i in review_ids:
        a = answers.get(str(i), {}).get("answer")
        if a is None:
            continue
        for n, x in enumerate(a.get("opinions", []), 1):
            rows.append({"id": i, "n": n, **{k: x.get(k) for k in OPINION_FIELDS}})
        wish_rows += [{"id": i, **{k: x.get(k) for k in WISH_FIELDS}} for x in a.get("wishes", [])]
        skip_rows += [{"id": i, **x} for x in a.get("skipped", [])]
    return pd.DataFrame(rows), pd.DataFrame(wish_rows), pd.DataFrame(skip_rows)


def all_quotes(answer):
    """Every quote an answer used: opinion and wish evidence, and the skipped parts."""
    return ([q for x in answer.get("opinions", []) + answer.get("wishes", []) for q in (x.get("evidence") or [])]
            + [x.get("quote") for x in answer.get("skipped", [])])


def uncovered_parts(text, quotes, min_words=3):
    """Parts of the review that no quote covers and that have at least `min_words` words: text the model may have missed."""
    covered = [False] * len(text)
    for q in quotes:
        for m in (re.finditer(re.escape(q), text) if isinstance(q, str) and q else []):
            covered[m.start():m.end()] = [True] * (m.end() - m.start())
    parts, cur = [], ""
    for ch, c in zip(text, covered):
        if not c:
            cur += ch
        elif cur:
            parts.append(cur)
            cur = ""
    parts.append(cur)
    return [p.strip(" ,.!?;:()-\n") for p in parts if len(re.findall(r"[A-Za-z']+", p)) >= min_words]
