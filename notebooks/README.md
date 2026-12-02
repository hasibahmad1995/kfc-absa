# Notebooks

The notebooks are numbered in the order the work was done. Many are experiments that failed; they are kept on purpose, because they show why the final design looks the way it does.
The story behind them is in [`../docs/project-story.md`](../docs/project-story.md).

**If you only open five:** 01 (data), 23 (final extraction run), 29 (test score), 31 (baseline comparison), 33 (judge check).

Every notebook is saved with its outputs. Model answers are cached in `data/interim/`, so re-running a notebook makes no new API calls.

## 1. Data
| # | What it does |
|---|---|
| 01 | Explore the reviews; each problem found leads to a change in the cleaning code |

## 2. Let the AI find the topics (did not work)
| # | What it does |
|---|---|
| 02 | Method A: a running topic list that grows while the AI reads |
| 03 | Method B: free topic names, grouped by embeddings and an LLM judge |
| 04 | Mid-way check of A and B on the 25 test reviews (summary numbers only) |
| 05 | Method B v2: plain names, loose clusters, then broader names |
| 06 | Method A v2: topics with one-line descriptions, standalone opinions |
| 07 | Method A v2 on all 225 reviews, then an AI merge check |
| 08 | Prompt v3 with invented examples (did not fix the lost context) |

## 3. Teach the model the author's rules (prompt v4 to v14)
| # | What it does |
|---|---|
| 09 | v4: two steps, break down with the whole review, then file |
| 10 | v5 on two models (gpt-oss-120b, GLM-5), with the author's own breakdowns as examples |
| 11 | v6: fixes, re-run only on the reviews that had faults |
| 12 | v7: the author's breakdown steps, almost word for word |
| 13 | v8: break down, then rewrite with context; one call never finished (cost cap added) |
| 14 | v9: rules by meaning, without lists |
| 15 | v9 on all 16 check reviews |
| 16 | v10 on GLM-5.3-Flash: normal vs minimal thinking |
| 17 | v10 on three models: GLM-5, gpt-oss-120b, GLM-5.3-Flash |
| 18 | v10 on all 225 reviews (later replaced: it used real reviews as examples) |
| 19 | v11: made-up examples, the fixed list of 15 topics, wishes |
| 20 | v12: fixes after notebook 19 |
| 21 | v13: never out of context |
| 22 | v14: the whole review is the context |
| **23** | **v14 on all 225 reviews: the final extraction (792 opinions, $0.32)** |

## 4. Detail below the topic (partly done)
| # | What it does |
|---|---|
| 24 | A description for each free sub-topic name |
| 25 | Merge sub-topics by description (mixed things with qualities) |
| 26 | Sub-topics from the opinions, clustered (the score picked too many groups) |
| 27 | Thing + opinion word + quality, from the opinion alone |
| 28 | The same, with the review as context (current best; not yet checked by a person) |

## 5. Evaluation
| # | What it does |
|---|---|
| 29 | Test score with a bootstrap range (22 blind reviews) |
| 30 | Baseline ladder: plain prompt, rules only, rules + examples |
| 31 | Three runs of each set-up, averages and ranges |
| 32 | Exact quotes and an AI judge for "stands alone", "adds nothing", "keeps the meaning" |
| 33 | Two judges, checked against a person on a blind sheet |

## Notes
- The 16 "check reviews" in notebooks 09-22 were used to tune the prompt. The 25 test reviews were kept apart; 22 of them were never looked at while writing the rules.
- Some notebooks write run logs to `dev/run/`, a local folder that is not in the repo.
- Notebook 07 reads answers made by a local run script (`dev/run/run_full.py`, not in the repo); its prompt is the one in notebook 06.
