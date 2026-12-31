"""Tests for the clarity classifier and its question writer. No model call; the data is made up."""
import numpy as np
import pytest

from kfc_absa.clarity import KINDS_2, SIGNALS, compare, features, models, search_signals, split
from kfc_absa.clarity_eval import (ASKERS, ASKERS_V1, PER_KIND, QUESTION_KINDS, QUESTION_WRITER_SYSTEM, QUESTION_WRITER_SYSTEM_V1,
                                   check_questions,
                                   question_writer_message)


def test_search_signals():
    matrix = np.eye(3)
    row_of = {10: 0, 11: 1, 12: 2}
    topics = {10: {"Food"}, 11: {"Food", "Price"}, 12: set()}
    s = search_signals([(10, 0.9), (11, 0.5), (12, 0.1)], matrix, row_of, topics)
    assert s["best score"] == 0.9 and s["mean of top 5"] == pytest.approx(0.5)
    assert s["topics in top 10"] == 2 and s["agreement in top 10"] == 0.0     # three different vectors
    same = search_signals([(10, 0.9), (10, 0.8)], matrix, row_of, topics)
    assert same["agreement in top 10"] == pytest.approx(1.0)
    assert search_signals([], matrix, row_of, topics) == dict.fromkeys(SIGNALS, 0.0)


def test_features_put_the_vector_first_then_the_signals():
    X = features([[1.0, 2.0]], [{"best score": 3, "mean of top 5": 4, "topics in top 10": 5, "agreement in top 10": 6}])
    assert X.tolist() == [[1, 2, 3, 4, 5, 6]]


def test_split_keeps_each_kind_in_both_halves():
    kinds = ["clear"] * 10 + ["vague"] * 10
    train, test = split(kinds, seed=1)
    assert len(train) == len(test) == 10 and not set(train) & set(test)
    assert sorted(kinds[i] for i in test).count("vague") == 5


@pytest.mark.slow
def test_compare_runs_all_three_models_and_finds_an_easy_pattern():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 6))
    y = np.where(X[:, 0] > 0, "vague", "clear")
    table, fitted = compare(X[:40], y[:40], X[40:], y[40:], folds=3)
    assert list(table["model"]) == list(models()) and set(fitted) == set(models())
    assert (table["macro F1 (held-out)"] > 0.8).all()
    assert {"found of clear (held-out)", "found of vague (held-out)"} <= set(table.columns)


def test_the_writer_prompt_names_every_kind_and_user_and_holds_no_review():
    assert len(ASKERS_V1) == 6 and "possible customer" in ASKERS_V1
    assert len(ASKERS) == 5 and "possible customer" not in ASKERS            # version 2: company members only
    assert "possible customer" not in QUESTION_WRITER_SYSTEM and "possible customer" in QUESTION_WRITER_SYSTEM_V1
    assert "\n5. staff trainer:" in QUESTION_WRITER_SYSTEM                  # numbered again
    for kind in QUESTION_KINDS:
        assert f"- {kind}:" in QUESTION_WRITER_SYSTEM
    for asker in ASKERS:
        assert asker in QUESTION_WRITER_SYSTEM
    assert "spread the messages" not in QUESTION_WRITER_SYSTEM.lower()   # one user per call
    assert question_writer_message(ASKERS[0]) == f"Write the questions of the {ASKERS[0]}."


def test_check_questions_keeps_good_ones_and_reports_problems():
    reply = {"questions": [{"kind": "clear", "question": "Is the chicken dry?", "why": "w"},
                           {"kind": "Vague", "question": "how is it", "why": "w"},
                           {"kind": "vague", "question": "How  is it", "why": "repeat"},
                           {"kind": "odd", "question": "x"},
                           {"kind": "clear", "question": "  "}]}
    seen = {"already written"}
    kept, problems = check_questions(reply, "marketing person", seen)
    assert [q["kind"] for q in kept] == ["clear", "vague"]
    assert kept[0] == {"asker": "marketing person", "kind": "clear", "question": "Is the chicken dry?", "why": "w"}
    assert any("repeat" in p for p in problems) and any("unknown kind" in p for p in problems)
    assert any("no text" in p for p in problems)
    assert any(f"not {PER_KIND}" in p for p in problems)
    assert "how is it" in seen
    again, problems2 = check_questions({"questions": [{"kind": "clear", "question": "HOW IS IT"}]}, "x", seen)
    assert again == [] and any("repeat" in p for p in problems2)


@pytest.mark.parametrize("reply", [None, [], {"questions": "x"}, {}])
def test_check_questions_handles_a_broken_reply(reply):
    assert check_questions(reply, "x")[0] == []


def test_contrastive_pairs_give_each_question_partners_of_both_kinds():
    from kfc_absa.clarity import contrastive_pairs
    texts = ["c1", "c2", "c3", "v1", "v2"]
    labels = ["clear", "clear", "clear", "vague", "vague"]
    pairs = contrastive_pairs(texts, labels, per_question=4, seed=0)
    assert len(pairs) == 5 * 4 * 2
    kind = dict(zip(texts, labels))
    for a, b, target in pairs:
        assert a != b
        assert target == (1.0 if kind[a] == kind[b] else 0.0)
    for t in texts:
        mine = [p for p in pairs if p[0] == t]
        assert sum(p[2] == 1.0 for p in mine) == 4 and sum(p[2] == 0.0 for p in mine) == 4
    assert pairs == contrastive_pairs(texts, labels, per_question=4, seed=0)


def test_contrastive_pairs_refuse_a_label_with_one_question():
    import pytest
    from kfc_absa.clarity import contrastive_pairs
    with pytest.raises(ValueError):
        contrastive_pairs(["a", "b", "c"], ["clear", "clear", "vague"])


def test_judge_prompt_has_the_topics_and_no_labelled_question():
    import yaml
    import pandas as pd
    from kfc_absa.clarity import JUDGE_SYSTEM_V2, judge_schema, judge_system
    for template in (None, JUDGE_SYSTEM_V2):
        _check_judge_prompt(judge_system({"Food": "How the food tastes.", "Service": "How the staff serve."}, template))
    assert judge_schema()["schema"]["properties"]["label"]["enum"] == ["clear", "vague"]


def _check_judge_prompt(system):
    import yaml
    import pandas as pd
    assert "- Food: How the food tastes." in system and "- Service: How the staff serve." in system
    labelled = [q["question"] for q in yaml.safe_load(open("data/labels/clarity_author_labels.yaml", encoding="utf-8"))]
    labelled += pd.read_csv("data/labels/clarity_questions_v2_check.csv", encoding="utf-8-sig")["question"].tolist()
    labelled += [q["question"] for q in yaml.safe_load(open("data/labels/clarity_questions_claude_v1.yaml", encoding="utf-8"))]
    assert not [q for q in labelled if q.lower() in system.lower()]


def test_judge_reads_the_label_and_reports_a_bad_reply():
    from kfc_absa.clarity import model_judge

    class Fake:
        def __init__(self, parsed):
            self.parsed = parsed

        def with_structured_output(self, schema, **kwargs):
            return self

        def invoke(self, messages):
            return {"parsed": self.parsed, "raw": None}

    log = []
    assert model_judge(Fake({"why": "names the food", "label": "clear"}), "s", log)("how are the fries") == "clear"
    assert log[0]["why"] == "names the food"
    assert model_judge(Fake({"why": "x", "label": "maybe"}), "s")("q") is None
    assert model_judge(Fake(None), "s")("q") is None
