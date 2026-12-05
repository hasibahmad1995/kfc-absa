# Data

```
raw/          the raw API answer (not in the repo)
processed/    reviews.csv: the 225 cleaned reviews
labels/       hand-made labels and the made-up prompt examples
interim/      saved model answers and results, so notebooks re-run without API calls
```

A version number in a file name (`v4` ... `v14`) is the prompt version that made it.
"Notebook 02" means `notebooks/02_*.ipynb`; "history 18" means `notebooks/history/18_*.ipynb` on the [`history` branch](https://github.com/hasibahmad1995/kfc-absa/tree/history/notebooks/history).

## The files that matter most

| File | What it holds | Made by |
|---|---|---|
| `processed/reviews.csv` | 225 reviews: stars, date, text, the reviewer's own food/service/atmosphere scores when given | `scripts/run_clean.py` |
| `interim/opinions_v14.csv` | **The final output:** 792 opinions with evidence quotes, topics and sentiment | notebook 02 |
| `interim/opinions_v14_wishes.csv`, `opinions_v14_skipped.csv` | Wishes (no sentiment) and the parts of reviews left out, each with a reason | notebook 02 |
| `processed/kfc_absa.db` | **The database:** reviews, opinions, topics, opinion vectors and a keyword index. Not in the repo: notebook 06 builds it | notebook 06 |
| `labels/sql_test_questions.yaml` | Text-to-SQL test: 13 questions, each with correct SQL written by hand | notebook 07 |
| `labels/test_set_25.csv` | Hand labels for the 25 test reviews | the author (AI draft, corrected by the author) |
| `labels/fewshot_v14.json` | The 25 made-up example reviews used in the final prompt | the author |

## labels/

| File | What it holds |
|---|---|
| `test_set_25.csv` | Test labels: review id, topic, sub-topic, sentiment, evidence quotes |
| `fewshot_v14.json` | Final prompt examples (made-up reviews); `fewshot_v11-13.json` are earlier versions |
| `fewshot_v10.json`, `fewshot_examples.csv` | Earlier examples built from real reviews (history notebooks 09-18); replaced by made-up ones |
| `merge_tuning_pairs.csv` | Pairs used to tune the merge cut-off in history notebook 25 |
| `judge_human_labels_v1.csv` (+ `_notes.md`) | The author's blind answers for the judge check (notebook 05) |
| `judge_check_sample_v1.csv` | The first judge-check sheet (history notebook 32), replaced by the one above |

## interim/, by prefix

| Prefix | Notebook | What it holds |
|---|---|---|
| `practice_*` | history 02-06, 08 | Answers on the 10 practice reviews |
| `test25_*` | history 04 | Mid-way check on the test reviews |
| `all_running_desc*`, `all_merge_suggestions_*` | history 07 | First full run (method A v2) and merge suggestions |
| `check_v{N}_*` | history 09-22 | Prompt version N on the 16 check reviews (answers, token use, cost) |
| `all_v10_*`, `opinions_v10*` | history 18 | Full run with prompt v10 (replaced by v14) |
| `all_v14_*`, `opinions_v14*` | 02 | Final full run with prompt v14 |
| `sub_aspect*` | history 24-26 | Sub-topic descriptions and merge groups |
| `opinion_words_*`, `word_categories_*`, `opinion_items_*`, `opinion_sub_aspects_v1.csv`, `opinion_judged_v1.json` | history 26-28 | Thing, opinion word and quality per opinion |
| `ladder_*` | history 30, 04 | Baseline ladder runs and their scores |
| `judge_*`, `opinion_quality_*` | history 32, 05 | AI judge answers, agreement and the judge-vs-person check |
