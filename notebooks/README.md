# Notebooks

Six main notebooks, one per step of the final pipeline. Read them in order.

| # | Notebook | What it does |
|---|---|---|
| 01 | [`01_data_exploration`](01_data_exploration.ipynb) | Explore the 225 reviews; each problem found leads to a change in the cleaning code |
| 02 | [`02_extract_opinions`](02_extract_opinions.ipynb) | The final prompt (v14) on all 225 reviews: 792 opinions with exact quotes, topics and sentiment ($0.32) |
| 03 | [`03_aspect_details`](03_aspect_details.ipynb) | Detail below each topic: the item and the quality judged (e.g. chicken > doneness). Not yet checked by a person |
| 04 | [`04_test_score`](04_test_score.ipynb) | Score on the 22 blind test reviews, with a bootstrap range: F1 0.89 (0.81-0.95) |
| 05 | [`05_baseline_comparison`](05_baseline_comparison.ipynb) | Plain prompt vs rules vs rules + examples, three runs each |
| 06 | [`06_judge_check`](06_judge_check.ipynb) | Exact quotes and opinions that stand alone, checked by two AI judges, and the judges checked against a person |

Every notebook is saved with its outputs, including the cost of its real run. Model answers are cached in `data/interim/`, so a re-run makes no new API calls (and shows $0 spent).

## history/: how the pipeline was found

The 27 earlier notebooks, under their original numbers. Most are attempts that failed; they are kept because they show why the final design looks the way it does.
The story behind them: [`../docs/project-story.md`](../docs/project-story.md). The main notebooks were originally numbered 23 (02), 28 (03), 29 (04), 31 (05) and 33 (06).

**Let the AI find the topics (did not work)**
| # | What it tried |
|---|---|
| 02 | A running topic list that grows while the AI reads |
| 03 | Free topic names, grouped by embeddings and an LLM judge |
| 04 | Mid-way check of both ways on the 25 test reviews (summary numbers only) |
| 05 | Plain names, loose clusters, then broader names |
| 06 | Topics with one-line descriptions, standalone opinions |
| 07 | Notebook 06's method on all 225 reviews, then an AI merge check |
| 08 | Prompt v3 with invented examples (did not fix the lost context) |

**Teach the model the author's rules (prompt v4 to v14)**
| # | What it tried |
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
| 18 | v10 on all 225 reviews (replaced: it used real reviews as examples) |
| 19 | v11: made-up examples, the fixed list of 15 topics, wishes |
| 20 | v12: fixes after notebook 19 |
| 21 | v13: never out of context |
| 22 | v14: the whole review is the context (became main notebook 02) |

**Detail below the topic**
| # | What it tried |
|---|---|
| 24 | A description for each free sub-topic name |
| 25 | Merge sub-topics by description (mixed things with qualities) |
| 26 | Sub-topics from the opinions, clustered (the score picked too many groups) |
| 27 | Item + opinion word + quality, from the opinion alone (became main notebook 03, with context) |

**Evaluation**
| # | What it tried |
|---|---|
| 30 | First run of each set-up (main notebook 05 adds runs 2 and 3) |
| 32 | The first AI judge; its problems led to main notebook 06 |

## Notes
- The 16 "check reviews" in history notebooks 09-22 were used to tune the prompt. The 25 test reviews were kept apart; 22 of them were never looked at while writing the rules.
- Some notebooks write run logs to `dev/run/`, a local folder that is not in the repo.
- History notebook 07 reads answers made by a local run script that is not in the repo; its prompt is the one in history notebook 06.
