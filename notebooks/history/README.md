# History notebooks: how the pipeline was found

This folder lives only on the `history` branch. The `master` branch keeps just the main notebooks of the final pipeline.

These are the earlier notebooks, under their original numbers. Most are attempts that failed or were replaced. They are kept because
they show why the final design looks the way it does. The story behind them: [`../../docs/project-story.md`](../../docs/project-story.md).

Main notebook numbers below are the ones on `master`: 01 data exploration, 02 extract opinions, 03 test score, 04 baseline comparison,
05 judge check, 06 database, 07 text-to-SQL, 08 RAG.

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

**Detail below the topic (not used: the author chose to stop at the topic)**
| # | What it tried |
|---|---|
| 24 | A description for each free sub-topic name |
| 25 | Merge sub-topics by description (mixed things with qualities) |
| 26 | Sub-topics from the opinions, clustered (the score picked too many groups) |
| 27 | Item + opinion word + quality, from the opinion alone |
| 28 | The same with the full review as context. Was main notebook 03. Its prompt named one item word itself, which biased the labels |
| 34 | An AI reading (Claude) of 30 random rows of notebook 28 |
| 35 | Thing judged + quality judged, as two levels (replaced: the author chose one level below the topic) |
| 36 | A check of notebook 35 |
| 37 | The model suggests new sub-aspect names (dropped) |
| 38 | Merge the model's sub-aspect names by description, with a reranker; the hand check was never done |
| 39 | Sub-aspects v1: notebook 28's groups, with the author's rules (same name as the topic = no sub-aspect, none under Unsure) |
| 40 | Sub-aspects v2: the model names each opinion's sub-aspect, then groups and describes them itself |

**Evaluation**
| # | What it tried |
|---|---|
| 30 | First run of each set-up (main notebook 04 adds runs 2 and 3) |
| 32 | The first AI judge; its problems led to main notebook 05 |

## Notes
- The main notebooks were first numbered 23 (02), 29 (03), 31 (04) and 33 (05).
- The 16 "check reviews" in notebooks 09-22 were used to tune the prompt. The 25 test reviews were kept apart; 22 of them were never
  looked at while writing the rules.
- Some notebooks write run logs to `dev/run/`, a local folder that is not in the repo.
- Notebook 07 reads answers made by a local run script that is not in the repo; its prompt is the one in notebook 06.
- Data paths are relative to this folder (`../../data/`), so run the notebooks from here.
