"""Tests for review counts. Opinions here are made up."""
import pandas as pd

from kfc_absa.review_counts import drop_repeats, one_row_per_aspect, review_counts

OPINIONS = pd.DataFrame([
    {"id": 1, "opinion": "The chicken was great.", "aspects": ["Food"], "sentiment": "positive"},
    {"id": 1, "opinion": "The wings were great.", "aspects": ["Food"], "sentiment": "positive"},   # repeat of the row above
    {"id": 1, "opinion": "The fries were soggy.", "aspects": ["Food"], "sentiment": "negative"},   # other sentiment: not a repeat
    {"id": 1, "opinion": "The staff were nice.", "aspects": ["Service"], "sentiment": "positive"},  # other aspect: not a repeat
    {"id": 2, "opinion": "The chicken was great.", "aspects": ["Food"], "sentiment": "positive"},   # other review: not a repeat
    {"id": 2, "opinion": "The chicken was raw.", "aspects": ["Food", "Food safety"], "sentiment": "negative"},
])


def test_an_opinion_with_two_aspects_gets_two_rows():
    rows = one_row_per_aspect(OPINIONS)
    assert len(rows) == 7
    assert rows[rows["opinion"] == "The chicken was raw."]["aspects"].tolist() == ["Food", "Food safety"]


def test_a_repeat_is_same_review_same_aspect_same_sentiment():
    kept = drop_repeats(one_row_per_aspect(OPINIONS))
    assert len(kept) == 6
    assert len(kept[(kept["id"] == 1) & (kept["aspects"] == "Food") & (kept["sentiment"] == "positive")]) == 1


def test_each_review_counts_once_per_aspect_and_sentiment():
    table = review_counts(one_row_per_aspect(OPINIONS))
    assert table.loc["Food", "positive"] == 2        # reviews 1 and 2, though review 1 said it twice
    assert table.loc["Food", "negative"] == 2
    assert table.loc["Food", "neutral"] == 0
    assert table.loc["Food", "positive and negative"] == 2
    assert table.loc["Service", "positive"] == 1
    assert table.loc["Food safety", "negative"] == 1
    assert table.loc["Service", "positive and negative"] == 0


def test_works_one_level_down_on_any_column():
    rows = pd.DataFrame([
        {"id": 1, "group": "waiting time", "sentiment": "negative"},
        {"id": 1, "group": "waiting time", "sentiment": "negative"},
        {"id": 2, "group": "waiting time", "sentiment": "negative"},
    ])
    assert review_counts(rows, by="group").loc["waiting time", "negative"] == 2
