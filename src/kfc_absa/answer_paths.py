"""The answer paths for one stand-alone question: the router picks the route, then the numbers path, the opinions path, both or
neither runs (router.answer()). This is notebook 11's wiring, moved here so the whole flow (flow.py) can use it.

- numbers: text-to-SQL (text_to_sql.py, notebook 07): the closest verified examples, the model's SQL on a read-only connection (one
  repair try), and a short answer from the rows.
- opinions: the planner sets the filters (planner.py, notebook 10), widen() loosens filters that leave too few opinions, the
  hybrid search with the reranker finds the 20 best opinions (rag_search.py), and the answer prompt v3 writes the answer with the
  opinion ids (rag_answer.py, notebook 09).

The router and the planner go through the Redis cache (cache.py) when caches are given. Every model call goes through call(name,
user, make), so a notebook can save each reply (SavedAnswers) and a re-run pays nothing; by default it just calls the model.
"""
from kfc_absa.config import PROJECT_ROOT
from kfc_absa.planner import (PLANNER_MODEL, PLANNER_PROVIDER, ask_planner, check_plan, filter_options, planner_system,
                              reply_schema as planner_schema, widen)
from kfc_absa.rag_answer import ANSWER_SYSTEM, answer as rag_answer, sources
from kfc_absa.rag_search import search
from kfc_absa.database import restaurants
from kfc_absa.router import answer as route_answer, ask_router, check_route, router_system
from kfc_absa.text_to_sql import (ANSWER_SYSTEM as SQL_ANSWER_SYSTEM, SYSTEM as SQL_SYSTEM_TEMPLATE, answer_question,
                                  closest_examples, load_yaml, schema_text)

LONG_MAX_TOKENS = 16000      # text-to-SQL and the answer: the settings of notebooks 07 and 09


SQL = ("sql v2", "semantic_layer.yaml")   # the SQL prompt's name and its semantic layer; v2 since 2026-12-25 (sentiment split)
SQL_V1 = ("sql", "semantic_layer_v1.yaml")


def prompts(con, ro, today, root=PROJECT_ROOT, sql=SQL):
    """{name: system text} for every prompt the paths use, built from the database and the semantic layer. today: the date the
    planner reads relative dates from ("last year"). sql: (name, semantic layer file), SQL or SQL_V1."""
    options = filter_options(con)
    return {"router v3": router_system(restaurants(con)), "planner": planner_system(options, today),
            sql[0]: SQL_SYSTEM_TEMPLATE.format(schema=schema_text(ro, load_yaml(root / "semantic" / sql[1]))),
            "sql answer v4": SQL_ANSWER_SYSTEM, "answer v3": ANSWER_SYSTEM}


def answer_paths(con, ro, client, embed, score_pairs, example_embed, today, router_cache=None, planner_cache=None, call=None,
                 trace=None, root=PROJECT_ROOT, router=None, sql=SQL, search_neither=True):
    """answer_one(question) -> router.Routed. con: the database (search); ro: a read-only connection (the model's SQL);
    client: openrouter(); embed / score_pairs: BGE-M3 and its reranker (rag_search.py); example_embed: the small model that picks
    the closest SQL examples (notebook 07: all-MiniLM-L6-v2); call(name, user, make) -> (reply, problems), default make();
    trace: a list that gets one entry per question with the route, the filters and any problems.
    router: (name, system text) to run an older router prompt (notebook 14's first demo ran ("router", ROUTER_SYSTEM_V1));
    default ("router v3", the prompt built from the database). sql: see prompts()."""
    from kfc_absa.llm import chat_json
    call = call or (lambda name, user, make: make())
    options = filter_options(con)
    texts = prompts(con, ro, today, root, sql)
    planner_sys, planner_sch = texts["planner"], planner_schema(options)
    sql_sys = texts[sql[0]]
    router_name, router_sys = router or ("router v3", texts["router v3"])
    examples = load_yaml(root / "semantic" / "verified_queries.yaml")
    tables = [t for (t,) in ro.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]

    def long_call(system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        reply, _, problems = chat_json(client, PLANNER_MODEL, msgs, provider=PLANNER_PROVIDER, max_tokens=LONG_MAX_TOKENS, tries=1)
        return reply, problems

    def cached(cache, name, question, make):
        if cache is None:
            reply, problems = call(name, question, make)
            return reply, problems, False
        return cache.ask(question, lambda q: call(name, q, make))

    def numbers(question):
        closest = closest_examples(question, examples, example_embed)
        ask = lambda system, user: call(sql[0] if system == sql_sys else "sql answer v4", user, lambda: long_call(system, user))[0]
        return answer_question(question, ro, sql_sys, closest, ask, tables)

    def opinions(question, note):
        reply, problems, from_cache = cached(planner_cache, "planner", question,
                                             lambda: ask_planner(client, question, planner_sys, planner_sch))
        filters, words, plan_problems = check_plan(reply, question, options) if reply else ({}, {}, problems)
        filters, widened = widen(con, filters)
        found = search(con, question, embed, score_pairs, filters=filters or None)
        note.update(filters=filters, filter_words=words, planner_from_cache=from_cache, planner_problems=plan_problems,
                    widen_note=widened)
        ask = lambda system, user: call("answer v3", user, lambda: long_call(system, user))[0]
        return rag_answer(question, sources(con, found), ask, filters or None)

    def answer_one(question):
        note = {"question": question}
        reply, problems, from_cache = cached(router_cache, router_name, question, lambda: ask_router(client, question, router_sys))
        route, reason, route_problems = check_route(reply)
        note.update(route=route, reason=reason, router_from_cache=from_cache, router_problems=problems + route_problems)
        out = route_answer(question, route, reason, numbers, lambda q: opinions(q, note), search_neither)
        if trace is not None:
            trace.append(note)
        return out
    return answer_one
