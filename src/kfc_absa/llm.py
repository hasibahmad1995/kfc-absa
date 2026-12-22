"""Calls to language models through OpenRouter: JSON answers, token use, saved answers and cost.

Offline mode: set the environment variable KFC_ABSA_OFFLINE=1. Then no model is ever called and no money is spent. The notebooks
re-run from their saved answers, and if an answer is missing, OfflineError says so instead of calling the model.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from dotenv import find_dotenv, load_dotenv
from openai import OpenAI

OPENROUTER_URL = "https://openrouter.ai/api/v1"


class OfflineError(RuntimeError):
    pass


def offline():
    return os.getenv("KFC_ABSA_OFFLINE") == "1"


def api_key(name="OPENROUTER_API_KEY"):
    load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv(name)
    if not key:
        raise RuntimeError(f"{name} is not set. Add it to the .env file.")
    return key


def openrouter(max_retries=10, timeout=600):
    """An OpenRouter client, or None in offline mode (no key needed then)."""
    if offline():
        return None
    return OpenAI(base_url=OPENROUTER_URL, api_key=api_key(), max_retries=max_retries, timeout=timeout)


def credits_used():
    """Money this OpenRouter key has used so far, in USD."""
    r = httpx.get(f"{OPENROUTER_URL}/key", headers={"Authorization": f"Bearer {api_key()}"}, timeout=30)
    return r.json()["data"]["usage"]


class CostMeter:
    """Measures what a block of calls costs:  with CostMeter() as m: ...  then m.cost (USD). Offline, the cost is 0."""

    def __enter__(self):
        self.cost = 0.0
        self.before = None if offline() else credits_used()
        return self

    def __exit__(self, *exc):
        if self.before is not None:
            # OpenRouter updates the usage some seconds after the calls, and in parts. One 10-second wait gave 0 (notebook 10,
            # section 8); stopping at the first change gave only part of the cost (section 9). So it checks every 10 seconds, up to
            # 6 times, and stops when the usage has moved and then stays the same for one check.
            last = self.before
            for _ in range(6):
                time.sleep(10)
                now = credits_used()
                if now != self.before and now == last:
                    break
                last = now
            self.cost = round(last - self.before, 4)
        return False


def parse_json(text):
    """The JSON in a model's answer, also when it is wrapped in a ``` block."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)


def usage_of(response):
    u = response.usage.model_dump()
    return {"prompt_tokens": u["prompt_tokens"],
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "completion_tokens": u["completion_tokens"],
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0}


def chat_json(client, model, messages, *, provider=None, require_parameters=True, reasoning=None, temperature=0,
              max_tokens=None, tries=2, schema=None, seed=None):
    """Ask for a JSON answer. Returns (answer, token use, problems).
    The answer is None when no try gave clean JSON; `problems` says what went wrong on each failed try.
    provider: pin one OpenRouter provider (no fallback to others). temperature=None leaves the model's default.
    schema: {"name", "strict", "schema"} forces the answer into that JSON shape (structured output); None asks for any JSON object.
    seed: asks the provider to repeat the same random choices for the same request (best effort, not guaranteed)."""
    if offline():
        raise OfflineError("a model call is needed, but KFC_ABSA_OFFLINE=1")
    body = {}
    if reasoning is not None:
        body["reasoning"] = reasoning
    if provider is not None:
        body["provider"] = {"order": [provider], "allow_fallbacks": False, **({"require_parameters": True} if require_parameters else {})}
    options = {k: v for k, v in (("temperature", temperature), ("max_tokens", max_tokens), ("seed", seed)) if v is not None}
    response_format = {"type": "json_schema", "json_schema": schema} if schema else {"type": "json_object"}
    problems = []
    for attempt in range(1, tries + 1):
        r = client.chat.completions.create(model=model, messages=messages, response_format=response_format,
                                           extra_body=body, **options)
        use = usage_of(r)
        content = r.choices[0].message.content
        if content:
            try:
                return parse_json(content), use, problems
            except json.JSONDecodeError as e:
                problem = f"answer is not clean JSON ({e}; {len(content)} characters)"
        else:
            problem = "empty answer"
        problems.append(f"try {attempt} of {tries}: {problem}, finish: {r.choices[0].finish_reason}, {use['completion_tokens']} tokens")
    return None, None, problems


class SavedAnswers(dict):
    """Model answers saved in a JSON file, so a re-run never asks the same thing twice."""

    def __init__(self, path):
        self.path = Path(path)
        super().__init__(json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {})

    def save(self):
        self.path.write_text(json.dumps(self, ensure_ascii=False, indent=1), encoding="utf-8")

    def fill(self, keys, ask, workers=4, log=print, save_each=True):
        """ask_all() into this file: saved after each new answer (save_each) or once at the end."""
        asked = ask_all(self, keys, ask, workers, log, on_answer=self.save if save_each else None)
        if asked and not save_each:
            self.save()
        return asked


def ask_all(store, keys, ask, workers=4, log=print, on_answer=None):
    """Call ask(key) for every key not yet in `store` (a dict), `workers` at a time, and put each answer in `store`.
    ask returns (answer, problems); an answer of None is left out and its problems are logged. Returns the number of keys asked."""
    todo = [k for k in keys if k not in store]

    def safe(k):
        try:
            return (k, *ask(k))
        except OfflineError:
            raise
        except Exception as e:
            return k, None, [f"error: {type(e).__name__}: {str(e)[:200]}"]

    with ThreadPoolExecutor(workers) as pool:
        for k, answer, problems in pool.map(safe, todo):
            for p in problems:
                log(f"{k}: {p}")
            if answer is not None:
                store[k] = answer
                if on_answer:
                    on_answer()
    return len(todo)
