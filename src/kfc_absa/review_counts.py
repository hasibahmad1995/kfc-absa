"""Count reviews per aspect and sentiment, so one review is never counted twice for the same thing.

The extraction gives one row per opinion, and one review can hold several opinions with the same aspect and sentiment
("chicken great, wings great" = Food positive twice). For reporting, each review counts at most once per
(aspect, sentiment): the question is "how many reviews said X", not "how many times was X said".
"""
import pandas as pd

SENTIMENTS = ["positive", "negative", "neutral"]


def one_row_per_aspect(opinions: pd.DataFrame, aspect_col: str = "aspects") -> pd.DataFrame:
    """Give an opinion with several aspects one row per aspect (a list in `aspect_col` becomes several rows)."""
    return opinions.explode(aspect_col).reset_index(drop=True)


def drop_repeats(rows: pd.DataFrame, by: str = "aspects", review_col: str = "id") -> pd.DataFrame:
    """Keep one row per review, `by` value and sentiment: a repeat is the same review, the same `by` and the same sentiment."""
    return rows.drop_duplicates([review_col, by, "sentiment"]).reset_index(drop=True)


def review_counts(rows: pd.DataFrame, by: str = "aspects", review_col: str = "id") -> pd.DataFrame:
    """Number of reviews per `by` value and sentiment, plus how many reviews are both positive and negative about it.

    `rows` has one row per opinion and aspect (see `one_row_per_aspect`), with columns `review_col`, `by` and "sentiment".
    """
    unique = drop_repeats(rows, by, review_col)
    table = pd.crosstab(unique[by], unique["sentiment"]).reindex(columns=SENTIMENTS, fill_value=0)
    polar = unique[unique["sentiment"].isin(["positive", "negative"])]
    both = polar.groupby([by, review_col])["sentiment"].nunique().eq(2).groupby(level=0).sum()
    table["positive and negative"] = both.reindex(table.index, fill_value=0).astype(int)
    table.columns.name = None
    return table.sort_values("negative", ascending=False)
