# KFC ABSA

Aspect-based sentiment analysis of Google Maps reviews for one KFC branch: what do customers like or dislike about the food, the service, the waiting time and so on, beyond a single star rating.

**Status:** data collection and cleaning are done. The sentiment analysis is the next step.

## Data
- 225 reviews of one branch, collected through [SerpApi](https://serpapi.com/)'s Google Maps Reviews API.
- Each review has a star rating, a date, free text, optional detail scores (food, service, atmosphere, wait time, order type, meal type, price per person) and sometimes a reply from the business.
- The reviewer identifier is dropped. The raw JSON is not in the repo; `data/processed/reviews.csv` is.

## How it works
```
SerpApi  ->  data/raw/raw_reviews.json  ->  data/processed/reviews.csv  ->  analysis
 scrape        (not in the repo)             flatten + normalize text
```
1. **Scrape** (`scripts/run_scrape.py`): follows the API's page tokens until the last page and saves the raw answer. Uses SerpApi credits, so it is run once.
2. **Clean** (`scripts/run_clean.py`): flattens each nested review into one row and adds `clean_text` (line breaks, extra spaces and curly quotes normalized) and the detected `language` with a confidence and a `language_reliable` flag. The original `text` is kept next to it. Case, punctuation and emoji are left alone because they can carry sentiment.

Decisions and problems found along the way are written up in [`notebooks/01_exploration.ipynb`](notebooks/01_exploration.ipynb). Why the data comes from SerpApi and not from a free browser scraper: [`docs/scraping-with-playwright.md`](docs/scraping-with-playwright.md) (Google shows a signed-out browser only 5 of 1,439 reviews, then asks to sign in).

## Project layout
```
src/kfc_absa/
    scraping.py     fetch_reviews(client, data_id)
    cleaning.py     flatten_reviews(raw), normalize_text(text)
    language.py     detect_languages(texts), add_language(df)
    profile.py      profile_texts(texts): counts only, never shows review text
    data_io.py      load/save the raw JSON and the CSV
    config.py       paths
scripts/            run_scrape.py, run_clean.py
notebooks/          01_exploration.ipynb
                    02-05: aspect extraction experiments (work in progress, practice reviews only)
docs/               write-ups of decisions, with screenshots in docs/img/; references.md lists sources
experiments/        one-off tests kept as evidence (not part of the pipeline)
data/               raw/ (git-ignored), processed/reviews.csv,
                    labels/test_set_25.csv (25 held-out test reviews, labelled by hand),
                    interim/ (saved LLM answers, so notebooks re-run without new API calls)
```

**Test labels.** The labels in `data/labels/test_set_25.csv` were first drafted with AI help, then reviewed and corrected by the author, who also set the labelling rules. These 25 reviews are never used to tune prompts.

## Design rule
Cleaning rules come from standards (Unicode categories) and from parameters, never from reading the data. Optional review fields are discovered from the data. `profile_texts` summarises a text column with counts only, so data you may not read can still be checked.

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
To scrape, copy `.env.example` to `.env` and put your SerpApi key in it:
```
python scripts/run_scrape.py
```
To rebuild the CSV from the raw file:
```
python scripts/run_clean.py
```

## Tests
```
pytest
```

## Roadmap
- [x] Keep emoji intact in `normalize_text`
- [x] Language detection
- [x] Tests for the cleaning functions
- [ ] Aspect-based sentiment analysis with an LLM, compared against the star ratings and the food/service/atmosphere scores
  - [ ] Discover the aspect list from the data (LLM proposes, a person approves), saved as configuration
  - [ ] Extract sentiment per aspect for each review with a fixed output schema, batched and validated
  - [ ] Build a table: one row per review, one column per aspect
