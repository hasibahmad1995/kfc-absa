# Plan

The next steps, in order. What is done and decided is in [progress.md](progress.md).
Update both files after every step.

## How each step is done

1. Explain it first in plain words. Since 2026-12-17 the goal is to finish the project for job and PhD applications: what I still need to learn goes on a private list (`learning/`), and the work goes on.
2. Build it as tested code in `src/kfc_absa/`.
3. Show it in the topic's existing notebook, saved with outputs. Every reported number comes from there.
4. Update the story, `progress.md`, this plan and `references.md` (for any paper or doc an idea comes from). Every failure goes into the "Problems and fixes" table in `progress.md`: what failed, how it was found, the fix, and where the full story is.
5. Before any paid model call, show the exact prompt and the cost, and wait for my OK.

## Next steps

1. **Test questions for RAG (moved up, 2026-12-17).** Step 6 is built, but its prompt can only be judged on questions it was not fixed on (see progress.md).

   **The set needs:**
   - questions the reviews answer, with the right opinions marked;
   - questions the reviews do not answer, where the right result is "not found";
   - each question marked with its type (yes/no, or "what do people say"), for decision 4.

   **Labels:**
   - One AI drafts them. It must not be the same AI as the checker being tested in decision 3, or the test would grade that AI against its own answers.
   - I check about 30 of them blind (I do not see the AI's label first).

   **Paid calls:** before each one, show me the exact prompt and the cost, and wait for my OK.

   **The test questions decide these 7 things:**
   1. Answer instructions v1 or v2. v2 stays only if it fixes more than it breaks.
   2. A minimum reranker score. Opinions below it are dropped before the answer AI sees them. If none are left: "not found", with no AI call.
   3. An "is it enough to answer?" check (CRAG; Google's sufficient context). Compare 4 setups: the answer AI alone; + the minimum score; + the check; + both. Keep the simplest one that works.
   4. **My idea:** shorter answers with truthful reasoning. The answer length depends on the question type: a yes/no question gets a short answer; "what do people say" gets a longer one.
   5. Is 10 opinions the right number to give the answer AI?
   6. MMR: off, 0.7 or 0.5.
   7. Embedding model: MiniLM or BGE-M3.

   Sources: references.md, "Saying not found".

   **Done (2026-12-18, notebook 09; details in progress.md, Decisions):** 1. v2 over v1; then v3 over v2 on 18 new held-out questions (my principle: every claim needs a reason; Claude's wording), now the default. Kept after the third test on 48 questions (2026-12-19): no measure proves either prompt better, v3 is not worse and shows a reason for every point (why: progress.md, Decisions). 2. No fixed minimum. 3. No check: v2 alone already says "not found" correctly. 4. Not taken. The tested line ("Start with a direct answer (yes, no, or mixed)") was Claude's wording, not my idea, and it pushed one answer into an unsupported "No". No further test: normal length stays. 5. 20 opinions. 6. MMR off. 7. BGE-M3 (to switch in the database and Elasticsearch).

   **This step is finished.** Uploaded in PR #8 (merged 2026-12-19). Done: BGE-M3 vectors in SQLite and Elasticsearch (notebooks 06, 08); notebook 09 in the READMEs and the story.
2. **Planner.** Follows the decided question order, sets the filters (built in RAG step 5, `search_filters.py`), and asks the user back when the question is unclear (see progress.md). Example of a mixed question: "What are the main concerns of customers who complained about staff attitude?" SQL finds those reviews and counts their other topics; RAG and the model summarise them with quotes.
3. **Test questions for text-to-SQL.**
   - Fix the semantic layer's percentage definition first (see Open in progress.md).
   - Run the 13 test questions with the model (paid; approved first).
4. **Pipeline for new reviews.** New reviews go through the same steps into SQLite and Elasticsearch.
   - My idea for new topics: each topic has a name and one description. A new opinion's description is compared with the saved ones: the same → join it, else → a new topic. Planned way: a vector search shortlist (top 5), then a reranker or model yes/no, then one final merge pass.
5. **API and tracing.** A way to ask questions from outside, with a log of each step.

## Only if the test questions show a need

- Rewording one search question in several ways.
- Parent-document search: find an opinion, then give the model the full review.

## Later, maybe

- Bring back GitHub test runs when the billing lock is fixed.
- Bigger data: UCSD Google Local reviews or the Yelp Open Dataset. Cost ideas for that: prompt caching, batch mode.
