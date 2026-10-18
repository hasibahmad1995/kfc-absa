"""Tests for language detection. Texts here are made up."""
import pandas as pd
from lingua import Language

from kfc_absa.language import add_language, detect_languages

ENGLISH = "The chicken was hot and the fries were crispy, we will definitely come back again."
FINNISH = "Ruoka oli erittäin hyvää ja palvelu oli nopeaa, suosittelen tätä paikkaa kaikille."


def test_long_texts_are_detected_and_reliable():
    out = detect_languages([ENGLISH, FINNISH])
    assert out["language"].tolist() == ["en", "fi"]
    assert out["language_reliable"].all()


def test_very_short_text_is_not_reliable():
    out = detect_languages(["ok"])
    assert not out.loc[0, "language_reliable"]


def test_missing_and_blank_texts_have_no_language():
    out = detect_languages([None, "   ", float("nan")])
    assert out["language"].isna().all()
    assert not out["language_reliable"].any()


def test_threshold_is_a_parameter():
    assert detect_languages(["ok"], min_confidence=0.0).loc[0, "language_reliable"]


def test_candidate_languages_can_be_limited():
    out = detect_languages([ENGLISH], languages=[Language.ENGLISH, Language.FINNISH])
    assert out.loc[0, "language"] == "en"
    assert out.loc[0, "language_confidence"] > 0.9


def test_add_language_puts_columns_after_the_text_column_and_keeps_rows():
    df = pd.DataFrame({"id": [1, 2], "clean_text": [ENGLISH, FINNISH], "rating": [5, 4]})
    out = add_language(df)
    assert list(out.columns) == ["id", "clean_text", "language", "language_confidence", "language_reliable", "rating"]
    assert out["id"].tolist() == [1, 2]
    assert "language" not in df.columns  # input not modified
