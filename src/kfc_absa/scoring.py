"""Score extracted opinions against the hand-labelled test reviews.

A review is scored as the set of (topic, sentiment) pairs it holds, each pair counted once per review (review_counts.drop_repeats).
Precision, recall and F1 come from the matches summed over the reviews. The range is a bootstrap over the reviews.
"""
import numpy as np
import pandas as pd

from kfc_absa.review_counts import drop_repeats, one_row_per_aspect


def gold_pairs(test_labels):
    """The test labels as one row per (review, topic, sentiment)."""
    return drop_repeats(test_labels.rename(columns={"master_aspect": "aspects"}))


def answer_pairs(answers):
    """Saved model answers ({review id: {"answer": ...}}) as one row per (review, topic, sentiment)."""
    rows = [{"id": int(i), "aspects": x.get("aspects") or [], "sentiment": x.get("sentiment")}
            for i, a in answers.items() for x in a["answer"].get("opinions", [])]
    return drop_repeats(one_row_per_aspect(pd.DataFrame(rows, columns=["id", "aspects", "sentiment"])))


def counts_per_review(gold, pred, review_ids, with_sentiment=True):
    """For each review: (matches, model only, test only), as an array with one row per review."""
    key = (lambda r: (r.aspects, r.sentiment)) if with_sentiment else (lambda r: r.aspects)
    out = []
    for i in review_ids:
        g = {key(r) for r in gold[gold["id"] == i].itertuples()}
        p = {key(r) for r in pred[pred["id"] == i].itertuples()}
        out.append((len(g & p), len(p - g), len(g - p)))
    return np.array(out)


def prf(counts):
    """Precision, recall and F1 from per-review counts."""
    tp, fp, fn = counts.sum(axis=0)
    p, r = tp / (tp + fp), tp / (tp + fn)
    return np.array([p, r, 2 * p * r / (p + r)])


def bootstrap_range(counts, rng, draws=2000):
    """95% range of (precision, recall, F1): resample the reviews with replacement `draws` times."""
    boot = np.array([prf(counts[rng.integers(0, len(counts), len(counts))]) for _ in range(draws)])
    return np.percentile(boot, [2.5, 97.5], axis=0)


def mean_prf(count_sets, rows=None):
    """Average (precision, recall, F1) over several runs, on the same reviews (`rows` picks a bootstrap sample)."""
    return np.mean([prf(c if rows is None else c[rows]) for c in count_sets], axis=0)
