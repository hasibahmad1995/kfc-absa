"""Filters for RAG search (step 5): search only the opinions that pass a yes/no check on their labels.

A filter is a dict. Every key is optional:
    {"topics":     ["Service"],                       the opinion has at least one of these topics
     "sentiment":  ["negative"],                      the opinion has one of these feelings
     "stars":      (1, 2),                            the review's stars, from and to, both included; None = no limit
     "date":       ("2025-01-01", "2025-12-31"),      the review's day, from and to, both included; None = no limit
     "review_ids": [3, 17]}                           the opinion comes from one of these reviews (for example, found by SQL)
Inside one key, any value may match (OR). Between keys, every key must match (AND). None or {} means no filter.

The same filter becomes a SQL condition for the SQLite searches (to_sql) and a list of filter clauses for Elasticsearch
(to_elastic), so both versions of the search keep exactly the same opinions.
"""
SENTIMENTS = ("positive", "negative", "neutral")
KEYS = ("topics", "sentiment", "stars", "date", "review_ids")


def check(filters):
    """Return the filter without empty keys; raise ValueError for an unknown key, feeling or range."""
    filters = {key: value for key, value in (filters or {}).items() if value is not None}
    unknown = set(filters) - set(KEYS)
    if unknown:
        raise ValueError(f"Unknown filter keys: {sorted(unknown)}. Known: {list(KEYS)}")
    bad = set(filters.get("sentiment", [])) - set(SENTIMENTS)
    if bad:
        raise ValueError(f"Unknown sentiment: {sorted(bad)}. Known: {list(SENTIMENTS)}")
    for key in ("stars", "date"):
        if key in filters:
            low, high = filters[key]
            if low is None and high is None:
                del filters[key]
                continue
            if low is not None and high is not None and low > high:
                raise ValueError(f"{key}: 'from' ({low}) is after 'to' ({high})")
    return filters


def describe(filters):
    """The filter in plain words, so the answer model knows which reviews the search used ("" for no filter):
    {"stars": (4, None), "sentiment": ["negative"]} -> "negative opinions; reviews with 4 stars or more"."""
    filters = check(filters)
    parts = []
    if "topics" in filters:
        parts.append("opinions on " + " or ".join(filters["topics"]))
    if "sentiment" in filters:
        parts.append(" or ".join(filters["sentiment"]) + " opinions")
    if "stars" in filters:
        low, high = filters["stars"]
        if low == high:
            stars = f"{low:g} star" + ("" if low == 1 else "s")
        elif high is None:
            stars = f"{low:g} stars or more"
        elif low is None:
            stars = f"{high:g} stars or fewer"
        else:
            stars = f"{low:g} to {high:g} stars"
        parts.append("reviews with " + stars)
    if "date" in filters:
        low, high = filters["date"]
        parts.append(f"reviews from {low} to {high}" if low and high else f"reviews from {low} on" if low else f"reviews up to {high}")
    if "review_ids" in filters:
        parts.append(f"{len(filters['review_ids'])} reviews chosen before the search")
    return "; ".join(parts)


def to_sql(filters):
    """(condition, parameters) for a query over `opinions o JOIN reviews r`. Dates in the database look like
    2025-12-31T15:40:14Z, so the day is the first 10 characters."""
    filters = check(filters)
    parts, params = [], []

    def one_of(column, values):
        parts.append(f"{column} IN ({', '.join('?' * len(values))})")
        params.extend(values)

    if "topics" in filters:
        topics = list(filters["topics"])
        parts.append(f"o.opinion_id IN (SELECT opinion_id FROM opinion_topics WHERE topic IN ({', '.join('?' * len(topics))}))")
        params.extend(topics)
    if "sentiment" in filters:
        one_of("o.sentiment", list(filters["sentiment"]))
    if "review_ids" in filters:
        one_of("o.review_id", [int(i) for i in filters["review_ids"]])
    for key, column in (("stars", "r.stars"), ("date", "substr(r.date, 1, 10)")):
        if key in filters:
            low, high = filters[key]
            if low is not None:
                parts.append(f"{column} >= ?")
                params.append(low)
            if high is not None:
                parts.append(f"{column} <= ?")
                params.append(high)
    return (" AND ".join(parts) or "1 = 1"), params


def to_elastic(filters):
    """A list of Elasticsearch filter clauses, for a bool query's "filter" and for the "filter" of a kNN search.
    A date like "2025-12-31" means midnight to Elasticsearch, so the end gets "||/d" (round up to the end of that day)."""
    filters = check(filters)
    clauses = []
    for key, field in (("topics", "topics"), ("sentiment", "sentiment"), ("review_ids", "review_id")):
        if key in filters:
            clauses.append({"terms": {field: list(filters[key])}})
    if "stars" in filters:
        low, high = filters["stars"]
        clauses.append({"range": {"stars": {k: v for k, v in (("gte", low), ("lte", high)) if v is not None}}})
    if "date" in filters:
        low, high = filters["date"]
        clauses.append({"range": {"date": {k: v for k, v in (("gte", low), ("lte", high and f"{high}||/d")) if v}}})
    return clauses
