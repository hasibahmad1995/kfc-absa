"""A cache for model replies, kept in Redis. Used first by the planner (notebook 10, section 11).

Why: the planner can give different filters when the same question is asked again (about 1 in 4 questions, notebook 10, section
10). With the cache, the first reply to a question is saved, and every later time the same question gets that saved reply: the same
filters, no model call, no cost, and no waiting.

How a key is made:  kfc-absa:<namespace>:<settings id>:<question>
- namespace: what is cached, for example "planner".
- settings id: a short fingerprint of everything that shapes the reply: the model, its settings, the prompt (which holds the topic
  list from the database and today's date) and the reply shape. If any of them changes, the keys change, so an old reply is never
  reused for new settings.
- question: written in lower case with single spaces, so "Is there car parking?" and "is there  car parking?" share one key.
  A question in other words ("Is there parking?") is a new key: this is an exact cache, not a cache by meaning.

Old keys expire after TTL_DAYS, so keys of old settings do not pile up.
Redis runs in Docker (docker-compose.yml): docker compose up -d.
"""
import hashlib
import json
import re

REDIS_URL = "redis://localhost:6379/0"
TTL_DAYS = 30


def connect(url=REDIS_URL):
    """A Redis client that returns text. Raises an error if Redis is not running."""
    import redis
    client = redis.Redis.from_url(url, decode_responses=True)
    client.ping()
    return client


def normalise(question):
    """Lower case, single spaces, no spaces at the ends."""
    return re.sub(r"\s+", " ", question).strip().lower()


def settings_id(*parts):
    """A short fingerprint (16 hex characters) of the settings. The same parts always give the same id."""
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class ReplyCache:
    """Saved replies for one namespace and one set of settings.
    client: a Redis client (connect()), or anything with get(key) and set(key, value, ex=seconds)."""

    def __init__(self, client, namespace, settings, ttl_days=TTL_DAYS):
        self.client, self.prefix, self.ttl = client, f"kfc-absa:{namespace}:{settings}:", ttl_days * 24 * 3600

    def key(self, question):
        return self.prefix + normalise(question)

    def get(self, question):
        """The saved reply, or None."""
        text = self.client.get(self.key(question))
        return None if text is None else json.loads(text)

    def put(self, question, reply):
        self.client.set(self.key(question), json.dumps(reply, ensure_ascii=False), ex=self.ttl)

    def ask(self, question, ask):
        """(reply, problems, from_cache). The saved reply if there is one; else ask(question) -> (reply, problems), and a reply that
        is not None is saved. A failed reply is not saved, so the question is asked again next time."""
        reply = self.get(question)
        if reply is not None:
            return reply, [], True
        reply, problems = ask(question)
        if reply is not None:
            self.put(question, reply)
        return reply, problems, False
