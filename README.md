# KFC ABSA: what customers really say about one restaurant

Aspect-based sentiment analysis (ABSA) of 225 Google Maps reviews of KFC Itis, Helsinki.
A star rating says *how* happy a customer was. This project finds *what* they praise or complain about: the food, the waiting time, wrong orders, cleanliness, and so on.

An LLM (GLM-5.3-Flash) breaks each review into small opinions. Each opinion is one sentence that makes sense on its own, with:

- the customer's **exact words** as evidence (checked by code: 100% word for word),
- one or more **topics** from a fixed list of 15 (Food, Service, Order accuracy, Food safety, ...),
- a **sentiment**: positive, negative or neutral.

> **Start here:** [`docs/project-story.md`](docs/project-story.md) tells the whole story: what was tried, what failed, how it was fixed, and what is still open.

## Results

| | |
|---|---|
| Reviews processed | 225 of 225 |
| Opinions extracted | 792 (3.5 per review), plus 6 wishes |
| Quotes found word for word in the review | 100% |
| Topic + sentiment on 22 blind test reviews | F1 0.90, range 0.85-0.95 (3 runs) |
| Opinions that make sense alone (AI judge, checked against a person) | 99%, against 63% for a plain prompt |
| Cost of the full run | $0.32 |

The rules were tested against a plain prompt with no rules. On topic + sentiment the gain is small and not proven (0.90 against 0.86).
The clear gain is in quotes and opinions that stand alone. Full evaluation: [`docs/rules-eval.md`](docs/rules-eval.md) ([PDF](docs/rules-eval.pdf)).

## Example

Review 7, one star:

> chicken was pink told the manager they said it was the marinate but marinate cannot go that deep into the chicken. This was not the first time me getting pink chicken NOT GOOD!!!

The model's output (`data/interim/opinions_v14.csv`):

| Opinion | Evidence (exact quotes) | Topics | Sentiment |
|---|---|---|---|
| The customer's chicken was pink; the manager said it was the marinade, but the customer does not believe the marinade can go that deep into the chicken. | "chicken was pink", "told the manager they said it was the marinate", "but marinate cannot go that deep into the chicken", "NOT GOOD!!!" | Food, Food safety, Management | negative |
| The customer has gotten pink chicken at this KFC more than once. | "This was not the first time me getting pink chicken" | Food, Food safety | negative |

Each opinion reads on its own, without the review. That matters for the next step: storing the opinions and searching them one by one.

## How it works

```
SerpApi ──> reviews.csv ──> LLM extraction (prompt v14) ──> opinions ──> evaluation
 scrape      clean, 225       one call per review:           792 rows     baseline, 3 runs,
             reviews          split, rewrite, quote,                       bootstrap ranges,
                              topic, sentiment                             AI judge + person
```

1. **Collect.** SerpApi's Google Maps Reviews API. A free browser scraper was tested first and fails after 5 reviews: [`docs/scraping-with-playwright.md`](docs/scraping-with-playwright.md).
2. **Clean.** Flatten, normalise text, detect language (`src/kfc_absa/`, with tests).
3. **Extract.** One LLM call per review. The prompt follows the author's labelling rules ([`docs/labelling-rules.md`](docs/labelling-rules.md)) and 25 made-up example reviews. No real review is in any prompt.
4. **Evaluate.** Against a hand-labelled test set, with a plain-prompt baseline, three runs per set-up, bootstrap ranges and a checked AI judge.

## Repository layout

```
docs/               project story, evaluation report, labelling rules, references
notebooks/          14 main notebooks, one per step (guide: notebooks/README.md); earlier attempts are on the history branch
src/kfc_absa/       the pipeline as tested modules: scraping, cleaning, language, prompts, llm (model calls, cost, offline mode),
                    extraction, review_counts, scoring, judge, database, text_to_sql, rag_search, search_filters, elastic, rag_answer,
                    rag_eval, planner (filters set by a model), cache (Redis), router (which path answers a question), decomposer
                    (splits a message into questions), rewrite_check (asks back when a rewrite adds anything), clarity, ask_back,
                    answer_paths and flow (the whole question flow, wired with LangGraph), and the *_eval modules for each test
semantic/           the text-to-SQL guide (semantic layer) and checked example queries
scripts/            run_scrape.py, run_clean.py, make_rules_eval_report.py
tests/              pytest tests for src/
data/               processed reviews, labels, and saved model answers (guide: data/README.md)
experiments/        the browser-scraper test, kept as evidence
docker-compose.yml  Elasticsearch, the search engine for RAG, and Redis, the cache for the planner and the router
```

Every number in the docs comes from a saved notebook with its outputs. Model answers are cached in `data/interim/`, so the notebooks re-run without new API calls.
Set `KFC_ABSA_OFFLINE=1` to re-run them with no model calls at all: a missing answer then stops the run instead of spending money.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d            # Elasticsearch on localhost:9200 (RAG, notebook 08) and Redis on localhost:6379 (cache, notebook 10); needs Docker
pytest                          # the Elasticsearch and Redis tests are skipped when they are not running
```

API keys go in a `.env` file (never committed): `SERP_API_KEY` (scraping), `OPENROUTER_API_KEY` (models), `GROQ_API_KEY` (older notebooks).

```
python scripts/run_scrape.py              # collect reviews (uses SerpApi credits)
python scripts/run_clean.py               # build data/processed/reviews.csv
python scripts/make_rules_eval_report.py  # rebuild the evaluation report from saved results
```

## Data and labels

- The reviewer's name is dropped. The raw API answer is not in the repo; `data/processed/reviews.csv` is.
- **Test labels** (`data/labels/test_set_25.csv`) were first drafted with AI help, then reviewed and corrected by the author, who also set the labelling rules. The 22 blind test reviews were never used to tune the prompt.

## Status and next steps

- [x] Data collection and cleaning
- [x] Opinion extraction on all 225 reviews (prompt v14)
- [x] Evaluation against a baseline, with a checked AI judge
- [x] Analysis kept at the topic level (attempts at finer detail are on the history branch)
- [x] SQLite database: reviews, opinions, topics, opinion vectors and a keyword index (notebook 06)
- [x] Text-to-SQL for counting questions: 13 of 13 test queries give the correct rows (notebook 07)
- [x] RAG for "what do people say" questions: hybrid search on Elasticsearch (BM25 + HNSW vectors), merged by RRF, then a reranker;
      filters (topic, feeling, stars, date, review ids); MMR for diverse results is built and tested, off;
      a written answer where every point has its opinion ids and a reason (notebook 08)
- [x] RAG test questions: 34 questions, 18 held out, and 48 written by another AI as different people who might ask; they chose BGE-M3, MMR off, no minimum score, 20 opinions and answer prompt v3 (notebook 09)
- [x] BGE-M3 vectors stored in SQLite and Elasticsearch (notebooks 06, 08)
- [x] A router that picks text-to-SQL, RAG, both or neither: 38 of 40 on new questions, with a safety net for "neither" (notebook 11)
- [x] A decomposer that splits a message into stand-alone questions and asks back about unclear parts, plus a rewrite check
      (3 runs, majority vote) so that nothing the user did not say is filled in (notebook 12)
- [x] The whole question flow wired with LangGraph: split, route, answer, ask back, chat memory (notebook 14)
- [ ] The final test of the whole system on new messages
- [ ] A small app to ask questions

Papers and docs behind the design choices: [`docs/references.md`](docs/references.md).
