# Progress

The tracker for this project: what is done, what was decided, and what is still open.
Read this file and [plan.md](plan.md) first when work starts again.
Update both after every step.
The full story with numbers is in [project-story.md](project-story.md).

Last update: 2026-12-19 (RAG tests done; prompt v3 kept; code review fixes; PR #8).

## Where the story is kept

| File | What it holds | Public? |
|---|---|---|
| [project-story.md](project-story.md) | The full story, chapter by chapter: what I built, what failed, how I fixed it, with numbers | yes |
| This file, "Problems and fixes" below | One row per failure: what failed, how it was found, the fix, where the full story is | yes |
| The notebooks' "Findings" cells | The evidence: every number comes from a saved notebook output | yes |
| `learning/mistakes-and-detours.md` | Claude's own mistakes and wasted detours | no (private) |
| `learning/to-learn.md` | What I still need to learn | no (private) |

## Where things stand now

- Pull requests #1 to #7 are merged. PR #8 holds the RAG tests (notebook 09), prompt v3 as the default, and the BGE-M3 switch.
- The branch `history` holds old notebooks from early attempts. It is kept apart on purpose and is never merged.
- 233 tests pass on my computer (`pytest`; start Elasticsearch first with `docker compose up -d`).
- **Now:** RAG test questions (notebook 09) done. All 7 decisions made: BGE-M3, MMR off, no minimum score, no extra check, 20 opinions, normal answer length, and answer prompt v3 (every point with ids and a reason), chosen on 18 new held-out questions. Testing cost $0.317 in all (notebook 09, section 12). The database and Elasticsearch now hold BGE-M3 vectors. Next: upload the RAG test work (asked first), then the planner. See [plan.md](plan.md).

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
| 2026-12-17 (in progress) | RAG test set: 34 questions (`data/labels/rag_test_questions.yaml`), written before any search for them; 4 search setups (MiniLM, MiniLM + MMR 0.7 / 0.5, BGE-M3) give their top 20; pools of 26-46 opinions (1,098 in all) labelled by Claude Haiku 5.5 ($0.02): 790 labels on the 25 answerable questions (325 yes). Author's blind check of 30 (`data/labels/rag_label_check_v1.csv`): the labeller agrees on 22 of the 25 the author could decide. Code `rag_eval.py`, 178 tests | notebook 09 |
| 2026-12-18 | Answer prompt v3, from my principle that every claim needs a reason (Claude wrote the wording): the model first lists its points, each with the opinion ids and one sentence on why, then writes the answer from those points only. Tested against v2 on 18 new held-out questions (`data/labels/rag_heldout_questions.yaml`), $0.035: both right on found / not found (18 of 18) and cite almost all right opinions (v2 96, v3 95 of 99); answers that claim too much: v2 3 of 15, v3 1 of 15. v3 is now the default (`ANSWER_SYSTEM`). 205 tests | notebook 09, section 10 |
| 2026-12-18 | Switched to BGE-M3: notebook 06 builds the database with BGE-M3 vectors (1,024 numbers; the same numbers notebook 09 tested), and the main Elasticsearch index `opinions` is rebuilt from it. SQLite and Elasticsearch give the same top 10 for four questions, in the same order, and the same top 5 after the reranker. The MiniLM vectors are kept (`data/interim/minilm_vectors.npz`), so the MiniLM steps of notebooks 08 and 09 re-run with the same results (notebook 08 uses its own index `opinions_minilm`). 209 tests | notebooks 06, 08 |
| 2026-12-19 | Third RAG test, 48 stakeholder questions written by DeepSeek V4.1 Flash, which never saw the reviews (six askers, CRAG question kinds, varied styles; $0.005; variety checked by code: no near repeats). v2 vs v3 with labels, answers and grades ($0.142), and a bootstrap check (10,000 rounds) of whether each difference is more than luck. v3 cites more right opinions (334 vs 312 of 447; higher in 96% of rounds, but the 95% range -3 to 47 includes 0, so not proven) but did not claim too much less often (14 of 40 vs 10 of 41; range includes 0). Most overreach on both sides is on "most"/ranking questions. 218 tests | notebook 09, section 11 |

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
| 2026-12-17 | Question 29 (gluten-free) was written as "not in the reviews", but review 71 says "the only gluten free option was fries" | A free word scan of all reviews and opinions (notebook 09, section 2) | Moved to yes/no. Question 30 (parking) marked a near miss: review 79 got a parking ticket, which does not answer it | notebook 09 |
| 2026-12-17 | The 4 search setups on 34 questions took 28 minutes on a laptop CPU (the reranker is slow) | Running notebook 09 | Search results and BGE-M3 vectors saved in `data/interim/` and reused | notebook 09 |
| 2026-12-17 | The labeller (Haiku) said "yes" to many opinions on questions the reviews cannot answer: 26 for "write a poem about chicken", 13 for "fried chicken at home". It judged the topic, not whether the opinion answers | Reading the label counts (notebook 09) | Labels of no-answer questions are not used; those questions are graded by what the answer AI does. "Best KFC in Finland" is a near miss (opinion 66: "the worst KFC branch in Helsinki") | notebook 09 |
| 2026-12-17 | "Is the restaurant easy to get to?": the one opinion that answers it (776, "near a metro station") was in no setup's top 20 (vector rank 190 with MiniLM, 60 with BGE-M3). Pooling never showed it to the labeller | Checking why question 8 had no right opinion | Added by hand as the right opinion; every setup scores 0 on it | notebook 09 |
| 2026-12-17 | A fixed minimum reranker score cannot separate "no answer" from "answer worded differently": many right opinions score below 0.01, like the no-answer questions | Score table, notebook 09 section 8 | No fixed minimum for now; the answer runs test an "is it enough?" check instead | notebook 09 |
| 2026-12-18 | The answer grader marked many correct sentences as "not backed". It saw only the opinions an answer cites, so any sentence about the other opinions ("no other opinion mentions gluten-free items") looked made up | Reading the flagged answers by hand, notebook 09 section 9 | Grade again with all the sources the answer model saw; author blind check of about 20 grades | notebook 09 |
| 2026-12-18 | Grader v2 (all sources) is still not reliable on "is every sentence backed?": it rejects fair wording and misses small made-up details ("vending machine"). Its "overreach" flags hold up | Claude's check of 20 grades (asked by the author; an AI check, not fully blind), notebook 09 | Decisions rest on the code scores (found / not found, right opinions cited) and the overreach flags, not on "supported" | notebook 09 |
| 2026-12-18 | The short-answer test ran Claude's wording ("Start with a direct answer (yes, no, or mixed)") and the record called it my idea. My idea was shorter answers with truthful reasoning | The author corrected the record | Record corrected in plan.md, this file, notebook 09 and the code; no further test, v2 at normal length stays | notebook 09 |
| 2026-12-18 | Prompt v2 answers sometimes claimed more than the opinions show: "mainly that items were missing"; a vegetarian menu "would include vegan options" | Overreach grades on the held-out questions, notebook 09 section 10 | Prompt v3: every point needs ids and a reason, and the answer reports who said what, never customers in general. v3 claimed too much in 1 of 15 answers against 3 of 15 | notebook 09 |
| 2026-12-19 | The stakeholder run cost $0.142, over the "at most $0.114" I approved | The cost meter in notebook 09 | The estimate allowed 4,000 output tokens per GLM answer while the calls allow 16,000, so it was not a true upper bound. Next estimates use each call's real token cap and keep the cost per step | notebook 09 |
| 2026-12-19 | On the stakeholder questions the labeller marked a right opinion for 47 of 48 questions, so "should say found" is not reliable there | Reading the questions both prompts called "not found" (health inspection, number of staff, Finnish questions) | The labeller's rule that wider-group opinions count ("the service is friendly" for "Are children treated well?") is too loose for this; the found/not-found score of that set is not used for decisions | notebook 09 |
| 2026-12-19 | Both prompts name a "most" when the question asks for one ("Which menu item gets the most praise?"), although the prompt forbids it | Overreach grades on the stakeholder questions | Not fixed by prompt wording: the planner should send "most / how many / which grew fastest" questions to text-to-SQL | notebook 09 |
| 2026-12-19 | v3's lead on right opinions was first reported as fairly sure; its 95% range (-3 to 47) includes 0, so it is not proven | The author asked for the range | The Done row and the Decisions row now give the range and say "not proven" | notebook 09, section 11 |
| 2026-12-19 | Code review of PR #8 found 1 real bug and 8 small ones. The bug: an answer to the v3 prompt with no "points" passed as clean. Small ones: labeller problems were dropped in notebook 09 for the held-out and stakeholder sets; build_index deleted the old index before checking the vectors; a null filter range crashed load_questions; "Isn't"/"Don't" questions were not seen as yes/no; askers were compared with case; an id like [3] crashed check_labels; a wrong docstring; a test path that depended on the folder | Code review before merging | All fixed, each with a test (226 tests); notebook 09 now prints label problems (none) | `rag_answer.py`, `rag_eval.py`, `elastic.py`, notebook 09 |
| 2026-12-19 | Second review of PR #8: the docs said testing cost $0.155, but notebook 09's paid runs add up to $0.317; three cost estimates said "at most" though they were not upper bounds; saved answers are found by the prompt's name, so an edited prompt would silently reuse old answers; small code gaps (point ids that are not numbers were dropped; a question vector from the wrong model gave a numpy error); progress.md, README and the story left out the third test | Second code review | Notebook 09 section 12 adds up every paid run from the saved files; estimates now say "about"; same_prompts() keeps each prompt's text in the saved answers and stops if it changes; the code gaps are reported with clear errors; docs updated (230 tests); results unchanged | notebook 09, `rag_eval.py`, `rag_answer.py`, `rag_search.py`, docs |
| 2026-12-19 | Third review of PR #8: a re-run of the labels or question-writer cell would have set its saved cost to $0 (the cost was replaced, not added); an id like "²" passes isdigit() but crashes int(); the prompt-text guard covered only the answer prompts; an unquoted date in a question file broke the run keys; grader v3's "where" list was lost when "unsupported" was also present; the v3 comment in the code gave only the held-out result | Third code review (its first finding, that notebook 08 shows saved v2 answers made by the old text, does not apply: notebook 08 never ran v2) | Costs are added; ids are read with isdecimal(); same_prompts() now guards the labeller, check, grader and question-writer files too (their prompts were checked unchanged since their runs); dates are read as text; "where" is kept; the comment gives both tests (233 tests); results unchanged | notebook 09, `rag_eval.py`, `rag_answer.py` |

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
| 2026-12-17 | No-answer questions and the counting question are graded by behaviour (no answer, nothing invented, no number), not by labels. Labels are used only for the answerable questions | The labeller marks topic matches as useful on off-topic questions; the author: "a counting question cannot be answered" by RAG |
| 2026-12-17 | The labels (Haiku) are good enough to compare search setups | Agreement with the author 22 of 25; all setups share the same labels |
| 2026-12-17 | MMR stays off | It lowered recall@10 (0.7: lower on 13 questions, higher on 3) and barely changed review variety (about 9.2 of 10 already) (notebook 09) |
| 2026-12-17 | Embedding model: BGE-M3 (search side). To switch in the database and Elasticsearch later | Even with MiniLM on English (5 better, 13 same, 5 worse); on the Finnish question MiniLM found none of the right opinions, BGE-M3 7 of the English top 10 (notebook 09) |
| 2026-12-17 | Goal: finish the project for job and PhD applications. What I still need to learn is listed privately and the work goes on | Time |
| 2026-12-18 | No fixed minimum reranker score (decision 2) | Even 0.01 leaves 9 of 24 answerable questions with nothing (BGE-M3 top 10); the scores only rank (notebook 09) |
| 2026-12-18 | No "is it enough?" check (decision 3) | Prompt v2 alone already said "not found" on every off-topic and missing question and answered every answerable one; the check only repeated that, at one more call per question (notebook 09) |
| 2026-12-18 | Answer prompt v2 stays (decision 1) | v1 said "not found" on the counting question and wrote one answer without a source; v2 made neither mistake and cited more right opinions (127 vs 122 of 139) (notebook 09) |
| 2026-12-18 | Decision 4: no further test; prompt v2 at normal length stays. My idea was shorter answers with truthful reasoning. The tested line "Start with a direct answer (yes, no, or mixed)" was Claude's wording, not mine | The tested short answers were a third shorter, but cited fewer right opinions (42 vs 46 of 58), and Claude's "yes, no, or mixed" line pushed one answer into an unsupported "No" (notebook 09) |
| 2026-12-18 | The answer step gets 20 opinions, not 10 (decision 5; `ANSWER_K` in rag_search.py) | The answers cite many more right opinions (214 vs 127) with no wrong "found" or "not found"; the cost is more "most"/"mainly" (overreach flags 6 vs 3) (notebook 09) |
| 2026-12-18 | Answer prompt v3 is the default (`ANSWER_SYSTEM`; v2 kept as `ANSWER_SYSTEM_V2` to compare). The principle (no claim without a reason) is mine; the prompt wording is Claude's | On 18 held-out questions, equal to v2 on found / not found and citations, and fewer answers that claim too much (1 vs 3 of 15). The gap is small (2 answers), so the main reason is the principle: every claim now shows its reason (notebook 09, section 10) |
| 2026-12-19 | v3 stays the default after the third test (48 DeepSeek questions) | No measure proves either prompt better: every 95% range includes 0 (right opinions cited +22, range -3 to 47; claims too much +4, range -3 to 11; held-out: -1, range -4 to 2, and -2, range -6 to 2). v3 is kept because (1) it is not shown to be worse, (2) it leans toward citing more right opinions (higher in 96% of rounds), (3) it writes a reason for every point, so each claim can be checked, which is the author's principle. Most claims that go too far come from "most"/ranking questions; the fix is the planner sending them to text-to-SQL, not the prompt (notebook 09, section 11) |

## Open

- Text-to-SQL has not been run with the model (paid; I approve the exact prompt first).
- The semantic layer's "share of a topic's opinions with a sentiment" counts opinions. It must follow the percentage rule above (`semantic/semantic_layer.yaml`; the rule is already coded in `src/kfc_absa/review_counts.py`).
- GitHub test runs can come back when the billing lock is fixed. The setup is in PR #4.
