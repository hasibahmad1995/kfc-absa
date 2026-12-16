# Plan

The next steps, in order. What is done and decided is in [progress.md](progress.md).
Update both files after every step.

## How each step is done

1. Explain it first in plain words. Build nothing until I understand it.
2. Build it as tested code in `src/kfc_absa/`.
3. Show it in the topic's existing notebook, saved with outputs. Every reported number comes from there.
4. Update the story, `progress.md`, this plan and `references.md` (for any paper or doc an idea comes from).
5. Before any paid model call, show the exact prompt and the cost, and wait for my OK.

## Next steps

1. **RAG step 5: filters.** Search only inside a group: topic, feeling, stars, date, or a list of review ids (from SQL). Code sets the filter for now; the planner sets it in step 3.
2. **RAG step 6: the written answer.** A model writes the answer from the found opinions and cites each one. It says "not found" when nothing fits. It also gets guardrails (limits on what it may answer); these are explained before they are built.
3. **Planner.** Follows the decided question order and asks the user back when the question is unclear (see progress.md). Example of a mixed question: "What are the main concerns of customers who complained about staff attitude?" SQL finds those reviews and counts their other topics; RAG and the model summarise them with quotes.
4. **Test questions (evaluation).**
   - Fix the semantic layer's percentage definition first (see Open in progress.md).
   - Text-to-SQL: run the 13 test questions with the model (paid; approved first).
   - RAG: questions with the right opinions written by me. Measure how many right opinions are found in the top k (Recall@k).
   - The results decide: MMR off, 0.7 or 0.5; embedding model MiniLM or BGE-M3.
5. **Pipeline for new reviews.** New reviews go through the same steps into SQLite and Elasticsearch.
   - My idea for new topics: each topic has a name and one description. A new opinion's description is compared with the saved ones: the same → join it, else → a new topic. Planned way: a vector search shortlist (top 5), then a reranker or model yes/no, then one final merge pass.
6. **API and tracing.** A way to ask questions from outside, with a log of each step.

## Only if the test questions show a need

- Rewording one search question in several ways.
- Parent-document search: find an opinion, then give the model the full review.

## Later, maybe

- Bring back GitHub test runs when the billing lock is fixed.
- Bigger data: UCSD Google Local reviews or the Yelp Open Dataset. Cost ideas for that: prompt caching, batch mode.
