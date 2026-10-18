"""Detect the language of each review text."""
import pandas as pd
from lingua import LanguageDetectorBuilder


def detect_languages(texts, min_confidence=0.5, languages=None):
    """One row per text: `language` (ISO 639-1 code), `language_confidence` (0-1)
    and `language_reliable` (confidence >= `min_confidence`).

    Short texts get low confidence, so they come out unreliable instead of
    being trusted. `languages` limits the candidates (a list of lingua
    `Language` values); by default every language is considered. Missing
    texts give an empty language and are never reliable.
    """
    builder = LanguageDetectorBuilder
    detector = (builder.from_languages(*languages) if languages else builder.from_all_languages()).build()

    rows = []
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            rows.append((None, None, False))
            continue
        best = detector.compute_language_confidence_values(text)[0]
        rows.append((best.language.iso_code_639_1.name.lower(), best.value, best.value >= min_confidence))
    return pd.DataFrame(rows, columns=["language", "language_confidence", "language_reliable"])


def add_language(df, text_column="clean_text", **kwargs):
    """Return `df` with the three language columns placed right after `text_column`."""
    result = detect_languages(df[text_column], **kwargs)
    df = df.drop(columns=list(result.columns), errors="ignore")
    position = df.columns.get_loc(text_column) + 1
    for offset, column in enumerate(result.columns):
        df.insert(position + offset, column, result[column].to_numpy())
    return df
