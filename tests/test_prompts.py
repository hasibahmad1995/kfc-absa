"""The prompts are fixed: the saved answers and every reported number come from these exact texts.
If one of these tests fails, a prompt was changed. That needs a new prompt version and a new run, not an edit."""
import hashlib

import pytest

from kfc_absa import prompts

FIXED = {
    "OPINIONS_V14": "1cf2a561863ff6f9d401887afc2483737c59633bfd466fd4988b9a74b540eb08",
    "BASELINE": "e3bafccb672299c6c3fe4c5a3bc97843eea2674558e1c63ceb10d19b76cfa8c3",
    "JUDGE_STANDALONE": "41a77085bf2d58ccb6dfc06ad2058794362838d10ff425a452e5a5c5dd193a2f",
    "JUDGE_FAITHFUL": "03705e9e2b6f809dbd909a0a997d4edfa922ec7ee84fbd52f2d7ebd74ec01b7c",
}


@pytest.mark.parametrize("name", FIXED)
def test_prompt_text_is_unchanged(name):
    assert hashlib.sha256(getattr(prompts, name).encode()).hexdigest() == FIXED[name]


def test_topics_fill_the_placeholder():
    text = prompts.render(prompts.BASELINE, {"Food": "The food.", "Service": "The staff."})
    assert "- Food: The food.\n- Service: The staff." in text and "{topic_lines}" not in text
