# Notebooks

Nine main notebooks, one per step of the pipeline. Read them in order. Each topic has one notebook; new work on a topic is added to
its notebook.

| # | Notebook | What it does |
|---|---|---|
| 01 | [`01_explore_reviews`](01_explore_reviews.ipynb) | Explore the 225 reviews; each problem found leads to a change in the cleaning code |
| 02 | [`02_extract_opinions`](02_extract_opinions.ipynb) | The final prompt (v14) on all 225 reviews: 792 opinions with exact quotes, topics and sentiment ($0.32) |
| 03 | [`03_score_test_set`](03_score_test_set.ipynb) | Score on the 22 blind test reviews, with a bootstrap range: F1 0.89 (0.81-0.95) |
| 04 | [`04_compare_baseline`](04_compare_baseline.ipynb) | Plain prompt vs rules vs rules + examples, three runs each |
| 05 | [`05_judge_opinions`](05_judge_opinions.ipynb) | Exact quotes and opinions that stand alone, checked by two AI judges, and the judges checked against a person |
| 06 | [`06_build_database`](06_build_database.ipynb) | The SQLite database: reviews, opinions, topics, a vector per opinion and a keyword index, checked against the source files ($0) |
| 07 | [`07_text_to_sql`](07_text_to_sql.ipynb) | Questions in plain English turned into safe SQL. The prompt and the 13 test questions with correct answers; the model run is not done yet |
| 08 | [`08_rag_search`](08_rag_search.ipynb) | Search the opinions, built one step at a time: keyword search (BM25), vector search, merge (RRF), reranker, Elasticsearch, MMR, filters, the written answer with citations |
| 09 | [`09_rag_eval`](09_rag_eval.ipynb) | Test questions for RAG: 34 questions with AI labels checked by me, search setups scored (recall), answer prompts compared and graded, then prompt v3 on 18 held-out questions and 48 questions written by another AI ($0.317 in all) |

Every notebook is saved with its outputs, including the cost of its real run. Model answers are cached in `data/interim/`, so a re-run
makes no new API calls (and shows $0 spent).

## Earlier attempts

The 35 earlier notebooks (failed or replaced attempts, under their original numbers) are on the
[`history` branch](https://github.com/hasibahmad1995/kfc-absa/tree/history/notebooks/history), with their own guide.
They show why the final design looks the way it does. The story behind them: [`../docs/project-story.md`](../docs/project-story.md).
