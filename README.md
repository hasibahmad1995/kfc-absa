# KFC ABSA: what customers really say about one restaurant

Aspect-based sentiment analysis (ABSA) of 225 Google Maps reviews of KFC Itis, Helsinki.
A star rating says *how* happy a customer was. This project finds *what* they praise or complain about: the food, the waiting time, wrong orders, cleanliness, and so on.

An LLM (GLM-5.3-Flash) breaks each review into small opinions. Each opinion is one sentence that makes sense on its own, with:

- the customer's **exact words** as evidence (checked by code: 100% word for word),
- one or more **topics** from a fixed list of 15 (Food, Service, Order accuracy, Food safety, ...),
- a **sentiment**: positive, negative or neutral.

> **Start here:** [`docs/project-story.md`](docs/project-story.md) tells the whole story: what was tried, what failed, how it was fixed, and what is still open.

## Results

| | |
|---|---|
| Reviews processed | 225 of 225 |
| Opinions extracted | 792 (3.5 per review), plus 6 wishes |
| Quotes found word for word in the review | 100% |
| Topic + sentiment on 22 blind test reviews | F1 0.90, range 0.85-0.95 (3 runs) |
| Opinions that make sense alone (AI judge, checked against a person) | 99%, against 63% for a plain prompt |
| Cost of the full run | $0.32 |

The rules were tested against a plain prompt with no rules. On topic + sentiment the gain is small and not proven (0.90 against 0.86).
The clear gain is in quotes and opinions that stand alone. Full evaluation: [`docs/rules-eval.md`](docs/rules-eval.md) ([PDF](docs/rules-eval.pdf)).

## Example

Review 7, one star:

> chicken was pink told the manager they said it was the marinate but marinate cannot go that deep into the chicken. This was not the first time me getting pink chicken NOT GOOD!!!

The model's output (`data/interim/opinions_v14.csv`):

| Opinion | Evidence (exact quotes) | Topics | Sentiment |
|---|---|---|---|
| The customer's chicken was pink; the manager said it was the marinade, but the customer does not believe the marinade can go that deep into the chicken. | "chicken was pink", "told the manager they said it was the marinate", "but marinate cannot go that deep into the chicken", "NOT GOOD!!!" | Food, Food safety, Management | negative |
| The customer has gotten pink chicken at this KFC more than once. | "This was not the first time me getting pink chicken" | Food, Food safety | negative |

Each opinion reads on its own, without the review. That matters for the next step: storing the opinions and searching them one by one.

## How it works

```
SerpApi ──> reviews.csv ──> LLM extraction (prompt v14) ──> opinions ──> evaluation
 scrape      clean, 225       one call per review:           792 rows     baseline, 3 runs,
             reviews          split, rewrite, quote,                       bootstrap ranges,
                              topic, sentiment                             AI judge + person
```

1. **Collect.** SerpApi's Google Maps Reviews API. A free browser scraper was tested first and fails after 5 reviews: [`docs/scraping-with-playwright.md`](docs/scraping-with-playwright.md).
2. **Clean.** Flatten, normalise text, detect language (`src/kfc_absa/`, with tests).
3. **Extract.** One LLM call per review. The prompt follows the author's labelling rules ([`docs/labelling-rules.md`](docs/labelling-rules.md)) and 25 made-up example reviews. No real review is in any prompt.
4. **Evaluate.** Against a hand-labelled test set, with a plain-prompt baseline, three runs per set-up, bootstrap ranges and a checked AI judge.

## Repository layout

```
docs/               project story, evaluation report, labelling rules, references
notebooks/          6 main notebooks, one per step; history/ keeps the 27 earlier attempts (guide: notebooks/README.md)
src/kfc_absa/       reusable code: scraping, cleaning, language detection, counting (with tests)
scripts/            run_scrape.py, run_clean.py, make_rules_eval_report.py
tests/              pytest tests for src/
data/               processed reviews, labels, and saved model answers (guide: data/README.md)
experiments/        the browser-scraper test, kept as evidence
```

Every number in the docs comes from a saved notebook with its outputs. Model answers are cached in `data/interim/`, so the notebooks re-run without new API calls.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

API keys go in a `.env` file (never committed): `SERP_API_KEY` (scraping), `OPENROUTER_API_KEY` (models), `GROQ_API_KEY` (older notebooks).

```
python scripts/run_scrape.py              # collect reviews (uses SerpApi credits)
python scripts/run_clean.py               # build data/processed/reviews.csv
python scripts/make_rules_eval_report.py  # rebuild the evaluation report from saved results
```

## Data and labels

- The reviewer's name is dropped. The raw API answer is not in the repo; `data/processed/reviews.csv` is.
- **Test labels** (`data/labels/test_set_25.csv`) were first drafted with AI help, then reviewed and corrected by the author, who also set the labelling rules. The 22 blind test reviews were never used to tune the prompt.

## Status and next steps

- [x] Data collection and cleaning
- [x] Opinion extraction on all 225 reviews (prompt v14)
- [x] Evaluation against a baseline, with a checked AI judge
- [ ] Finer detail below each topic (thing + quality, e.g. chicken > doneness): built in notebook 03, not yet checked by a person
- [ ] SQLite database of reviews, opinions and topics
- [ ] Text-to-SQL for counting questions and RAG for "why" questions, with a router that picks one or both
- [ ] A small app to ask questions

Papers and docs behind the design choices: [`docs/references.md`](docs/references.md).
