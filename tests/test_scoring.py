"""Tests for test-set scoring. The labels and answers here are made up."""
import numpy as np
import pandas as pd

from kfc_absa.scoring import answer_pairs, bootstrap_range, counts_per_review, gold_pairs, mean_prf, prf

GOLD = gold_pairs(pd.DataFrame([
    {"id": 1, "master_aspect": "Food", "sentiment": "negative"},
    {"id": 1, "master_aspect": "Food", "sentiment": "negative"},      # said twice: counts once
    {"id": 1, "master_aspect": "Service", "sentiment": "positive"},
    {"id": 2, "master_aspect": "Price & value", "sentiment": "negative"},
]))
ANSWERS = {"1": {"answer": {"opinions": [{"aspects": ["Food"], "sentiment": "negative"},
                                         {"aspects": ["Food", "Overall"], "sentiment": "negative"}]}},
           "2": {"answer": {"opinions": [{"aspects": ["Price & value"], "sentiment": "positive"}]}}}


def test_counts_per_review_are_matches_model_only_test_only():
    c = counts_per_review(GOLD, answer_pairs(ANSWERS), [1, 2])
    assert c.tolist() == [[1, 1, 1],          # review 1: Food match; Overall extra; Service missed
                          [0, 1, 1]]          # review 2: wrong sentiment = one extra and one missed


def test_without_sentiment_only_the_topic_must_match():
    assert counts_per_review(GOLD, answer_pairs(ANSWERS), [2], with_sentiment=False).tolist() == [[1, 0, 0]]


def test_precision_recall_f1():
    p, r = 4 / 5, 4 / 6                                    # 4 matches, 1 model only, 2 test only
    assert np.allclose(prf(np.array([[3, 1, 0], [1, 0, 2]])), [p, r, 2 * p * r / (p + r)])


def test_bootstrap_is_repeatable_with_the_same_seed():
    c = np.array([[3, 1, 0], [1, 1, 2], [2, 0, 1]])
    a = bootstrap_range(c, np.random.default_rng(0), draws=200)
    b = bootstrap_range(c, np.random.default_rng(0), draws=200)
    assert np.array_equal(a, b) and (a[0] <= a[1]).all()


def test_mean_over_runs():
    runs = [np.array([[1, 0, 0]]), np.array([[1, 1, 1]])]
    assert np.allclose(mean_prf(runs), [(1 + 0.5) / 2, (1 + 0.5) / 2, (1 + 0.5) / 2])
