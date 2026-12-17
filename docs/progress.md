# Progress

The tracker for this project: what is done, what was decided, and what is still open.
Read this file and [plan.md](plan.md) first when work starts again.
Update both after every step.
The full story with numbers is in [project-story.md](project-story.md).

Last update: 2026-12-17 (answer step built; test questions next).

## Where the story is kept

| File | What it holds | Public? |
|---|---|---|
| [project-story.md](project-story.md) | The full story, chapter by chapter: what I built, what failed, how I fixed it, with numbers | yes |
| This file, "Problems and fixes" below | One row per failure: what failed, how it was found, the fix, where the full story is | yes |
| The notebooks' "Findings" cells | The evidence: every number comes from a saved notebook output | yes |
| `learning/mistakes-and-detours.md` | Claude's own mistakes and wasted detours | no (private) |
| `learning/to-learn.md` | What I still need to learn | no (private) |

## Where things stand now

- All 6 pull requests are merged. RAG step 6 (the written answer) is built but not committed yet.
- The branch `history` holds old notebooks from early attempts. It is kept apart on purpose and is never merged.
- 161 tests pass on my computer (`pytest`; start Elasticsearch first with `docker compose up -d`).
- **Next step:** test questions for RAG. See [plan.md](plan.md).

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
| PR #6, 2026-12-16 | RAG step 5, filters: topic, feeling, stars, date, review ids. The filter runs inside both searches (inside kNN for vectors). SQLite and Elasticsearch keep the same opinions for all 8 filters tried. 134 tests | Chapter 8, notebook 08 |
| 2026-12-17 | RAG step 6, the written answer: GLM-5.3-Flash answers from the top 10 opinions and cites each point by id; code checks every cited id; no sources means "not found" with no call. First prompt (v1) on 6 questions, $0.0011: 2 problems (a "No" from a missing opinion; a filtered search answered as if it covered all reviews). Fixed prompt (v2) built, not run yet. 161 tests | Chapter 8, notebook 08 |

## Problems and fixes

Every failure gets a row here, as it happens. Earlier details are in the story's chapters.

| When | What failed | How it was found | Fix | Where |
|---|---|---|---|---|
| 2026-11 | A free browser scraper (Playwright) saw only 5 of 1,439 reviews, then asked to sign in | Test run with screenshots | Paid API (SerpApi): 225 reviews | Chapter 1 |
| 2026-11 | The AI made its own topic names: too many, too narrow; clustering joined names that only shared a word | Check on the 25 test reviews (21 and 33 names against my 15) | My fixed list of 15 topics | Chapter 2 |
| 2026-11 | Opinions lost their context; "overall" became a catch-all | Reading the full run (887 opinions) | My rules: the whole review is the context; 14 prompt versions | Chapters 2-3 |
| 2026-11 | One call never finished and used most of the money of its run ($0.60 for 16 reviews) | Cost of the run | Cap on answer length, a retry, a failure log | Chapter 3 |
| 2026-11 | A rule with a list of things to keep was read as "keep every word" | Reading outputs | Rules by meaning, never lists | Chapter 3 |
| 2026-11 | Real reviews were used as examples in the prompt | I spotted it | Made-up reviews in the same style | Chapter 3 |
| 2026-11 to 12 | Detail below the topic: merged groups mixed things and qualities; a score picked 339 groups | Reading the groups | Set aside; analysis stays at topic level | Chapter 4 |
| 2026-12-06 | HNSW and MMR were left out "because the data is small" | I asked where they were | Elasticsearch with HNSW; MMR built | Chapter 8 |
| 2026-12-10 | MMR with λ 0.5 picked off-topic opinions: reranker and similarity scores were on different scales | Notebook 08 | Scores rescaled per question; MMR off until the test questions | Chapter 8 |
| 2026-12-16 | GitHub test runs stopped by a billing lock on the account | Every pull request run | Removed; tests run locally | Chapter 9 |
| 2026-12-16 | Filtering after a top-10 vector search found 0 of the 2 matching opinions | Notebook 08 | The filter runs inside the search | Chapter 8 |
| 2026-12-16 | Answer prompt v1: "No" from a missing opinion (cashiers); a 4-5 star search answered as if it covered all reviews | Reading the 6 answers against their sources | Prompt v2 and the filter named in the message; not tested on the same 6 | Chapter 8, notebook 08 |
| 2026-12-17 | Checking v2 on the same 6 questions would be overfitting | I pointed it out | v1 and v2 compared on new test questions | plan.md |
| 2026-12-17 | The search returns its top 10 even for "What is the capital of Finland?" | Notebook 08 | Minimum score and/or an "is it enough?" check, chosen on the test questions | plan.md, references.md |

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
| 2026-12-17 | The fixed answer prompt (v2) is not tried on the 6 questions it was fixed on. v1 and v2 are compared on new RAG test questions | Testing on the same questions would be overfitting; a fix can also break other answers |
| 2026-12-17 | Add a minimum reranker score, chosen on the test questions. Test questions include ones the reviews cannot answer | The search always returns its top 10, even for "capital of Finland"; real systems cut weak results and test "not found" (references.md) |
| 2026-12-17 | The RAG test questions decide 7 things: answer instructions v1 or v2; a minimum reranker score; an "is it enough?" check (4 setups compared, the simplest that works is kept); answer length by question type (my idea; the planner sets it); 10 opinions or another number; MMR off, 0.7 or 0.5; MiniLM or BGE-M3. Labels are drafted by an AI that is not the checker being tested, and I check about 30 blind | One test set for all open choices; an AI must not grade its own answers |
| 2026-12-17 | Goal: finish the project for job and PhD applications. What I still need to learn is listed privately and the work goes on | Time |

## Open

- Text-to-SQL has not been run with the model (paid; I approve the exact prompt first).
- The semantic layer's "share of a topic's opinions with a sentiment" counts opinions. It must follow the percentage rule above (`semantic/semantic_layer.yaml`; the rule is already coded in `src/kfc_absa/review_counts.py`).
- MMR setting and embedding model wait for the test questions.
- GitHub test runs can come back when the billing lock is fixed. The setup is in PR #4.
