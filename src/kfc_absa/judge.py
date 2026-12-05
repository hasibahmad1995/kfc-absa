"""AI judges of opinion quality, and how well they agree with each other and with a person.

Three yes/no questions per opinion:
- stands_alone: can a reader understand it without the review? (prompts.JUDGE_STANDALONE, sees only the opinion)
- adds_nothing and keeps_meaning: is it true to the review? (prompts.JUDGE_FAITHFUL, sees the review and the opinion)
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from kfc_absa.llm import OfflineError, api_key, offline, openrouter, parse_json
from kfc_absa.prompts import JUDGE_FAITHFUL, JUDGE_STANDALONE

JUDGES = {"haiku-5.5": "anthropic/claude-haiku-5.5", "gpt-oss-120b": "openai/gpt-oss-120b"}
QUESTIONS = {"stands_alone": "standalone", "adds_nothing": "faithful", "keeps_meaning": "faithful"}   # question -> prompt


def standalone_messages(opinion):
    return [{"role": "system", "content": JUDGE_STANDALONE}, {"role": "user", "content": f"Sentence: {opinion}"}]


def faithful_messages(stars, review, opinion):
    return [{"role": "system", "content": JUDGE_FAITHFUL},
            {"role": "user", "content": f"Review ({int(stars)} stars): {review}\n\nOpinion: {opinion}"}]


class Judges:
    """Sends a question to a judge. gpt-oss-120b runs on Groq's free tier until its daily limit, then on Groq through OpenRouter."""

    def __init__(self):
        self.router = openrouter(timeout=300)
        self.groq = None
        if not offline():
            import groq
            self.groq_errors = groq
            self.groq = groq.Groq(api_key=api_key("GROQ_API_KEY"), max_retries=2, timeout=300)
        self.groq_daily_limit_hit = False

    def ask(self, judge, messages):
        """Returns (answer, prompt tokens, completion tokens, route)."""
        if offline():
            raise OfflineError("a judge call is needed, but KFC_ABSA_OFFLINE=1")
        if judge == "gpt-oss-120b":
            while not self.groq_daily_limit_hit:
                try:
                    r = self.groq.chat.completions.create(model=JUDGES[judge], messages=messages, temperature=0,
                                                          response_format={"type": "json_object"})
                    return parse_json(r.choices[0].message.content), r.usage.prompt_tokens, r.usage.completion_tokens, "groq"
                except self.groq_errors.RateLimitError as e:
                    if "per day" in str(e) or "TPD" in str(e):
                        self.groq_daily_limit_hit = True
                        print("Groq daily limit hit -> OpenRouter from now on")
                    else:
                        time.sleep(float(e.response.headers.get("retry-after", 20)))
            extra, options = {"provider": {"order": ["groq"], "allow_fallbacks": False}}, {"temperature": 0}
        else:
            extra, options = {}, {}
        r = self.router.chat.completions.create(model=JUDGES[judge], messages=messages, response_format={"type": "json_object"},
                                                extra_body=extra, **options)
        return parse_json(r.choices[0].message.content), r.usage.prompt_tokens, r.usage.completion_tokens, "openrouter"


def verdict_key(judge, setup, review_id, n, prompt):
    return f"{judge}|{setup}|{review_id}|{n}|{prompt}"


def verdict(saved, judge, setup, review_id, n, question):
    """A judge's true/false answer to one question, or None when it is missing or not true/false."""
    v = saved.get(verdict_key(judge, setup, review_id, n, QUESTIONS[question]), {}).get("answer", {})
    return v.get(question) if isinstance(v.get(question), bool) else None


def agreement(a, b, both_sides_mixed=True):
    """How often two yes/no answer lists agree, and Cohen's kappa (agreement beyond chance). Rows where either is missing are
    left out. Kappa is None when it cannot be read: with both_sides_mixed, unless each side gave both answers; otherwise,
    unless at least one side did."""
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna()
    a, b = a[ok].astype(bool), b[ok].astype(bool)
    readable = (a.nunique() == 2 and b.nunique() == 2) if both_sides_mixed else (a.nunique() + b.nunique() > 2)
    kappa = round(cohen_kappa_score(a, b), 2) if readable else None
    return {"items": int(ok.sum()), "agreement": float((a == b).mean()), "kappa": kappa, "a_no": int((~a).sum()), "b_no": int((~b).sum())}


def bootstrap_share(rows, column, review_ids, draws):
    """Share of rows where `column` is true, and its 95% range from resampling the reviews (`draws`: lists of review ids)."""
    by_review = {i: rows[rows["id"] == i] for i in review_ids}
    boot = [pd.concat([by_review[i] for i in d])[column].astype(float).mean() for d in draws]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return rows[column].astype(float).mean(), lo, hi
