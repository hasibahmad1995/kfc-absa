"""Tests for the AI-judge helpers (no API calls). Answers here are made up."""
import numpy as np
import pandas as pd
import pytest

from kfc_absa.judge import Judges, agreement, bootstrap_share, verdict, verdict_key
from kfc_absa.llm import OfflineError


def test_verdict_reads_only_true_or_false():
    saved = {verdict_key("j", "s", 1, 1, "faithful"): {"answer": {"adds_nothing": True, "keeps_meaning": "yes"}}}
    assert verdict(saved, "j", "s", 1, 1, "adds_nothing") is True
    assert verdict(saved, "j", "s", 1, 1, "keeps_meaning") is None     # not a true/false answer
    assert verdict(saved, "j", "s", 1, 1, "stands_alone") is None      # missing


def test_agreement_leaves_out_missing_answers():
    k = agreement([True, False, None, True], [True, True, True, True], both_sides_mixed=False)
    assert k["items"] == 3 and k["agreement"] == pytest.approx(2 / 3) and k["kappa"] is not None


def test_kappa_is_none_when_it_cannot_be_read():
    assert agreement([True, False], [True, True])["kappa"] is None                         # one side gave one answer
    assert agreement([True, True], [True, True], both_sides_mixed=False)["kappa"] is None  # nobody said no


def test_share_with_a_range_over_reviews():
    rows = pd.DataFrame({"id": [1, 1, 2], "ok": [True, False, True]})
    rng = np.random.default_rng(0)
    point, lo, hi = bootstrap_share(rows, "ok", [1, 2], [rng.choice([1, 2], 2) for _ in range(50)])
    assert point == pytest.approx(2 / 3) and lo <= point <= hi


def test_judges_never_call_offline(monkeypatch):
    monkeypatch.setenv("KFC_ABSA_OFFLINE", "1")
    with pytest.raises(OfflineError):
        Judges().ask("haiku-5.5", [])
