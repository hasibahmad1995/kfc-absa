# Progress

The tracker for this project: what is done, what was decided, and what is still open.
Read this file and [plan.md](plan.md) first when work starts again.
Update both after every step.
The full story with numbers is in [project-story.md](project-story.md).

Last update: 2026-12-16 (filters built).

## Where things stand now

- Master has everything. All 5 pull requests are merged. No branch has work waiting.
- The branch `history` holds old notebooks from early attempts. It is kept apart on purpose and is never merged.
- 134 tests pass on my computer (`pytest`; start Elasticsearch first with `docker compose up -d`).
- **Next step:** RAG step 6, the written answer. See [plan.md](plan.md).

## Done

| When | Work | Where |
|---|---|---|
| Before PR #1 | 225 Google Maps reviews (Nov 2021 to Sep 2026) through SerpApi. A free browser scraper (Playwright) saw only 5 of 1,439 reviews | Chapter 1, notebook 01 |
| PR #1, 2026-12-02 | GLM-5.3-Flash splits each review into opinions: exact quote, topics from a fixed list of 15, feeling. 792 opinions, 6 wishes, 50 parts left out with a reason, $0.32. Few-shot examples are made up, not real reviews | Chapters 2-3, notebook 02 |
| PR #1 | Evaluation on 22 unseen test reviews, 3 runs each. Topic + feeling F1: my rules 0.90, plain instruction 0.86 (gap not proven). Only the rules give exact quotes and opinions that stand alone. An AI judge (Haiku) agreed with my own labels 90-100% | Chapter 5, notebooks 03-05 |
| PR #2, 2026-12-05 | SQLite database `data/processed/kfc_absa.db`: reviews, opinions, topics, vectors (MiniLM, 384 numbers each), keyword index | Chapter 6, notebook 06 |
| PR #2 | Text-to-SQL built: semantic layer, 5 checked examples, safety checks, one repair try. 13 test questions with SQL I checked. Not run with the model yet | Chapter 7, notebook 07 |
| PR #2 | All notebook logic moved into tested code in `src/kfc_absa/`; notebooks only call it | `src/`, `tests/` |
| PR #3, 2026-12-09 | RAG search in Elasticsearch 9.5.7 (Docker): keyword search (BM25, top 50), vector search (HNSW, top 50), RRF merge (k = 60, keep 30), reranker `BAAI/bge-reranker-v2-m3` (keep k). Same results as the SQLite version | Chapter 8, notebook 08 |
| PR #4, 2026-12-10 | Tests ran on GitHub for every change | Chapter 9 |
| PR #5, 2026-12-16 | RAG step 4b, MMR (more varied results): built and tested, off by default. λ = 0.7 with scores rescaled per question stayed mostly on topic; λ = 0.5 drifted off topic | Chapter 8, notebook 08 |
| 2026-12-16 | GitHub test runs removed: a billing lock on the account stopped every run before it started | Chapter 9 |
| 2026-12-16 | RAG step 5, filters: topic, feeling, stars, date, review ids. The filter runs inside both searches (inside kNN for vectors). SQLite and Elasticsearch keep the same opinions for all 8 filters tried. 134 tests | Chapter 8, notebook 08 |

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11 | Analysis stays at the topic level (15 topics). Detail below the topic is set aside | Sub-topic tries failed or are unchecked (chapter 4); they can return if search tests need them |
| 2026-12-02 | Food, service and atmosphere stars are only the reviewer's own Google scores. Never worked out from opinions | They are the customer's numbers, not ours |
| 2026-12-06 | Extra Google fields (order type, price, meal type) are not in the database | Mostly empty (order type 70 of 225), groups too small |
| 2026-12-06 | Embedding model stays all-MiniLM-L6-v2 for now | Compare with BGE-M3 on the test questions, keep the better one |
| 2026-12-06 | Reranker: `BAAI/bge-reranker-v2-m3`. The small ms-marco reranker was rejected | Its top 5 for "rude cashier" were worse (notebook 08) |
| 2026-12-08 | Search runs in Elasticsearch (not Qdrant, pgvector, OpenSearch or Vespa). SQLite stays for text-to-SQL | Industry standard with keyword and vector search in one place |
| 2026-12-08 | **Percentage rule.** Count each review once per (topic, feeling). Two negative staff opinions in one review = 1 negative. One positive + one negative = 1 positive and 1 negative, never "mixed". % negative = negative ÷ all for that topic, so the parts add up to 100%. Always show the count. "How common" is a separate number: reviews that mention the topic ÷ 225 | "Mixed" would hide a complaint |
| 2026-12-08 | **Question order.** (1) Rewrite the question so it stands alone. (2) One model call splits it into SQL parts and RAG parts, run in order; review ids found by SQL go to RAG as a filter. (3) Reword only the RAG parts for search | Research in `references.md`, "Question handling" |
| 2026-12-09 | **Unclear questions.** Ask the user back. No silent defaults. Clear questions run directly | Aliannejadi et al. 2019 |
| 2026-12-15 | MMR stays off until the test questions decide between off, 0.7 and 0.5 | 4 questions are too few to decide |
| 2026-12-16 | GitHub test runs removed; tests run locally | Account billing lock |
| 2026-12-16 | Filters run inside the search, not after it. For now code sets them; the planner sets them later | Filtering after a top-10 search left 0 of 2 matching opinions (notebook 08) |
| 2026-12-16 | "Complaints" means the feeling filter (negative), not low stars | A 1-2 star review can still praise the staff (notebook 08) |

## Open

- Text-to-SQL has not been run with the model (paid; I approve the exact prompt first).
- The semantic layer's "share of a topic's opinions with a sentiment" counts opinions. It must follow the percentage rule above (`semantic/semantic_layer.yaml`; the rule is already coded in `src/kfc_absa/review_counts.py`).
- MMR setting and embedding model wait for the test questions.
- GitHub test runs can come back when the billing lock is fixed. The setup is in PR #4.
