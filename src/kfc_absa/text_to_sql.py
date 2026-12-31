"""Text-to-SQL: turn a question into a safe SQL query, run it, and answer.

The parts, in order:
1. Schema prompt   - the semantic layer (what tables and terms mean) plus the live schema and topic list read from the database.
2. Examples        - the verified question/SQL pairs closest in meaning to the question.
3. Generate        - the model writes one SQL query, or says the data cannot answer.
4. Validate        - the query is parsed; only one read-only SELECT on known tables passes, with a row limit.
5. Run             - on a read-only connection, with a time limit.
6. Repair          - if steps 4 or 5 fail, the error goes back to the model once.
7. Answer          - the model writes a short answer from the result rows.

The model call is passed in as a function `ask(system, user) -> dict`, so this file makes no API calls itself and can be tested offline.
"""
import itertools
import json
import sqlite3
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sqlglot
import yaml
from sqlglot import exp

ROW_LIMIT = 200
TIME_LIMIT_S = 5


class UnsafeSQL(ValueError):
    pass


# 1. Schema prompt -------------------------------------------------------------------------------------------------

def load_yaml(path):
    return yaml.safe_load(open(path, encoding="utf-8"))


def schema_text(con, layer):
    """The semantic layer plus what the database says: column types and the topic list with descriptions."""
    lines = [layer["about"].strip(), "", "SQLite tables:"]
    for table, info in layer["tables"].items():
        types = {name: typ for _, name, typ, *_ in con.execute(f"PRAGMA table_info({table})")}
        lines.append(f"\n{table}: {info['description']}")
        lines += [f"  - {col} ({types[col]}): {desc}" for col, desc in info["columns"].items()]
    lines.append("\nTopic list (topics.topic, with what each covers):")
    lines += [f"  - {t}: {d}" for t, d in con.execute("SELECT topic, description FROM topics ORDER BY topic")]
    lines.append("\nRules:")
    lines += [f"  - {r}" for r in layer["rules"]]
    lines.append("\nTerms:")
    lines += [f"  - {term}: {' '.join(str(d).split())}" for term, d in layer["terms"].items()]
    return "\n".join(lines)


# 2. Examples ------------------------------------------------------------------------------------------------------

def closest_examples(question, examples, embed, k=3):
    """The k verified examples whose questions are closest in meaning. `embed` maps a list of texts to unit vectors."""
    vecs = embed([question] + [e["question"] for e in examples])
    scores = vecs[1:] @ vecs[0]
    return [examples[i] for i in np.argsort(-scores)[:k]]


# 3. Generate ------------------------------------------------------------------------------------------------------

SYSTEM = """You write SQLite queries that answer questions about a database. Read the schema, its rules and its terms below, and follow them.

{schema}

Write one SELECT query that answers the question. Select only the columns the answer needs.
If the database cannot answer the question, do not write a query; say why instead.
Return JSON only: {{"sql": "..."}} or {{"sql": null, "reason": "..."}}"""


def user_message(question, examples):
    shots = "\n\n".join(f"Question: {e['question']}\nSQL: {' '.join(e['sql'].split())}" for e in examples)
    return f"Examples of checked questions and their SQL:\n\n{shots}\n\nQuestion: {question}"


# 4. Validate ------------------------------------------------------------------------------------------------------

def validate(sql, allowed_tables, row_limit=ROW_LIMIT):
    """Return the query with a row limit if it is one read-only SELECT on allowed tables; raise UnsafeSQL otherwise."""
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"the query does not parse: {e}") from None
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeSQL("write exactly one statement")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQL("only SELECT queries are allowed")
    if any(isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command))
           for node in tree.walk()):
        raise UnsafeSQL("only SELECT queries are allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    used = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
    unknown = used - {t.lower() for t in allowed_tables}
    if unknown:
        raise UnsafeSQL(f"unknown tables: {sorted(unknown)}")
    if tree.args.get("limit") is None:
        tree = tree.limit(row_limit)
    return tree.sql(dialect="sqlite")


# 5. Run -----------------------------------------------------------------------------------------------------------

def connect_read_only(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)


def run(con, sql, time_limit=TIME_LIMIT_S):
    start = time.monotonic()
    con.set_progress_handler(lambda: int(time.monotonic() - start > time_limit), 10_000)
    try:
        return pd.read_sql_query(sql, con)
    finally:
        con.set_progress_handler(None, 0)


# 6 and 7. The whole flow ------------------------------------------------------------------------------------------

ANSWER_SYSTEM_V1 = """You answer a question about restaurant reviews from the result of a database query. Use only the numbers and names in the
result. Write one or two short sentences. Return JSON only: {"answer": "..."}"""

# v2 (2026-12-22): the author's rule, after two v1 sentences dropped part of the question (notebook 07, Part B).
ANSWER_SYSTEM_V2 = """You answer a question about restaurant reviews from the result of a database query. Use only the numbers and names in the
result. Write one or two short sentences. Do not leave out any important keyword of the question. Return JSON only: {"answer": "..."}"""

# v3 (2026-12-22): v2 did not fix them, so the message also carries the query (the author's call), and one rule says to use it.
ANSWER_SYSTEM_V3 = """You answer a question about restaurant reviews from the result of a database query. Use only the numbers and names in the
result. Write one or two short sentences. The message also gives the query that made the result: say what it counted and every
condition it sets. Return JSON only: {"answer": "..."}"""

# v4 (2026-12-22): v3 kept every condition but described the query in database words ("joined to opinion_topics", "LIMIT 200").
ANSWER_SYSTEM_V4 = """You answer a question about restaurant reviews from the result of a database query. Use only the numbers and names in the
result. Write one or two short sentences. The message also gives the query that made the result: use it to say exactly what was
counted, with every condition it sets, in plain words. Do not describe the query itself. Return JSON only: {"answer": "..."}"""

ANSWER_SYSTEM = ANSWER_SYSTEM_V4          # the default since 2026-12-22 (notebook 07, Part B)


def answer_message(question, rows, sql=None):
    """The user message of the answer step: the question, the query (only when `sql` is given) and at most 50 result rows as CSV."""
    query = f"Query:\n{sql}\n\n" if sql else ""
    return f"Question: {question}\n\n{query}Query result (CSV):\n{rows.head(50).to_csv(index=False)}"


@dataclass
class Result:
    question: str
    sql: str | None = None
    rows: pd.DataFrame | None = None
    answer: str | None = None
    cannot_answer: str | None = None
    error: str | None = None
    tries: list = field(default_factory=list)


def answer_question(question, con, system, examples, ask, allowed_tables, write_answer=True, answer_system=ANSWER_SYSTEM,
                    show_query=True):
    """Run the flow for one question. `ask(system, user)` returns the model's JSON as a dict (or None)."""
    res = Result(question)
    user = user_message(question, examples)
    for attempt in (1, 2):                                   # 2 = the one repair try
        reply = ask(system, user) or {}
        sql = reply.get("sql")
        res.tries.append(reply)
        if not sql:
            res.cannot_answer = reply.get("reason") or "no query returned"
            return res
        try:
            res.sql = validate(sql, allowed_tables)
            res.rows = run(con, res.sql)
            res.error = None
            break
        except (UnsafeSQL, sqlite3.Error, pd.errors.DatabaseError) as e:
            res.error = f"{type(e).__name__}: {e}"
            user = f"{user}\n\nYour query:\n{sql}\nfailed with: {res.error}\nFix it."
    if res.rows is not None and write_answer:
        res.answer = (ask(answer_system, answer_message(question, res.rows, res.sql if show_query else None)) or {}).get("answer")
    return res


# Scoring ----------------------------------------------------------------------------------------------------------

def _norm(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return round(float(v), 2)
    return str(v).strip().lower()


def same_result(predicted, gold, ordered=False):
    """Execution match: the gold columns must appear in the predicted result with the same rows.
    Extra predicted columns are allowed. Numbers are compared at 2 decimals. Row order counts only when `ordered`."""
    if predicted is None or len(predicted) != len(gold):
        return False
    gold_cols = [[_norm(v) for v in gold.iloc[:, j]] for j in range(gold.shape[1])]
    pred_cols = [[_norm(v) for v in predicted.iloc[:, j]] for j in range(predicted.shape[1])]
    for pick in itertools.permutations(range(len(pred_cols)), len(gold_cols)):
        g_rows = list(zip(*gold_cols))
        p_rows = list(zip(*(pred_cols[i] for i in pick)))
        if ordered and p_rows == g_rows:
            return True
        key = lambda row: json.dumps(row, default=str)
        if not ordered and sorted(p_rows, key=key) == sorted(g_rows, key=key):
            return True
    return False
