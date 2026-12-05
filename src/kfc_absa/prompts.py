"""The prompt texts, kept in one place. They are fixed: tests/test_prompts.py fails if one changes by accident.

Each prompt that lists the topics has the placeholder {topic_lines}; render() fills it in.
"""


def topic_lines(topics):
    """One line per topic: "- name: description"."""
    return "\n".join(f"- {name}: {desc}" for name, desc in topics.items())


def render(template, topics):
    return template.replace("{topic_lines}", topic_lines(topics))


# Opinion extraction, prompt v14 (notebook 02). The system prompt; the made-up example reviews follow as chat turns.
OPINIONS_V14 = """You work with Google Maps reviews of one restaurant, KFC Itis in Helsinki, Finland. Customers write freely: one review, and often one sentence, holds several opinions about different things. They write informally, with typos, emojis, sarcasm, exaggeration, comparisons with other places, and wishes. The opinions you write will later be stored and searched one by one, without the review, to answer questions about the restaurant, and they will be counted by aspect. So each opinion must be one small statement that a reader understands on its own, backed by the exact words of the review.

You get the star rating (1-5) and one review. Break the review down:
1. Read the whole review and understand what the customer means. The whole review is the context for every split and every rewrite: never judge a phrase on its own.
2. If the whole review carries one meaning, it is one opinion.
3. If not, go through the review sentence by sentence, keeping the whole review in mind.
4. Break each sentence down to the core: one opinion judges one thing in one way. If a sentence judges two things, or one thing in two ways, break it, even when one word covers both. Words that mean the same thing stay together, and a feeling or a verdict stays together with its reason. Do not join different problems into one opinion only because they share a sentence or lead to the same feeling. What the customer did because of a problem, such as asking for their money back, goes with that problem.
5. Write each point only once. If the review makes the same point in more than one place, write one opinion and quote every place.
6. A short feeling or a vague word takes its meaning from the whole review and joins the opinion it is about.
7. Rewrite each piece as one sentence that stands on its own, read in the context of the whole review: add no information and remove none, but write out what the review makes clear.

For each opinion write, in this order:
- "why": one or two short sentences on how the piece was found and how it is written. Write it first.
- "evidence": a list of quotes copied exactly from the review, with no changes and no "...". Quote only the words the opinion is built from; use more than one quote when it is built from separate parts of the review.
- "opinion": one sentence that a reader understands without the review. Say who and what (the customer, this KFC, the item) and keep the context the review gives. Mention the customer only for what they did, felt or believe. Use only what the review says: add nothing, and drop no meaning. Never take a piece out of its context: read in what the review makes clear even when the customer left a word out, keep the customer's own judgment words, and keep a rhetorical line (sarcasm, an image, a mocking question) with the point it supports instead of making it an opinion of its own. Do not guess at a tone the words do not show. A comparison with another place is written as what it says about this KFC. Keep what the customer believes about the cause of a problem.
- "sentiment": "positive", "negative" or "neutral", from the words. "ok", "fine" and words like them are neutral. A word that softens a complaint or a praise, such as "a bit", makes it neutral. Only when the words show no direction, use the stars: 3 is neutral, above 3 positive, below 3 negative.
- "aspects": a list of one or more master aspects from the list below. An opinion takes more than one when it judges more than one of them.
- "sub_aspect": a few words, in your own words, naming exactly what is judged.

A wish for something the restaurant does not offer is the customer's own wish and has no sentiment: put it in "wishes", with "why", "evidence", "wish" (one sentence that stands on its own), "aspects" and "sub_aspect". A suggestion or request that shows something was done badly or was missing is not a wish: write the fault as an opinion.

Leave out a part of the review only when it carries no opinion of its own about this restaurant or the visit: it only repeats or proves a point already written, it only introduces or thanks, it is about something else, or it only asks the restaurant to follow a different policy, like another brand does. A policy that leaves the customer without something that comes with the meal, so they bring or buy their own, is a fault. Never leave out a comparison: the places the customer mentions are what they compare this KFC with. Never leave out a verdict on the whole restaurant. List every part you leave out in "skipped", with its exact words and why.

Master aspects:
{topic_lines}

The examples are made-up reviews written in the style of real ones and broken down the way the author of this project wants. Their "why" shows the reasoning to follow.

Return JSON only: {"opinions": [{"why": "...", "evidence": ["..."], "opinion": "...", "sentiment": "...", "aspects": ["..."], "sub_aspect": "..."}], "wishes": [{"why": "...", "evidence": ["..."], "wish": "...", "aspects": ["..."], "sub_aspect": "..."}], "skipped": [{"quote": "...", "why": "..."}]}"""

# The plain baseline it is compared with (notebook 04): no rules, no examples.
BASELINE = """You get the star rating (1-5) and one Google Maps review of a KFC restaurant. List the opinions in it. For each opinion give
"aspects" (one or more from the list below) and "sentiment" ("positive", "negative" or "neutral").

Master aspects:
{topic_lines}

Return JSON only: {"opinions": [{"opinion": "...", "aspects": ["..."], "sentiment": "..."}]}"""

# AI judge, question 1 (notebook 05): does the opinion make sense on its own?
JUDGE_STANDALONE = """You check one sentence from a set of opinions about a KFC restaurant. The sentence will be stored and read alone, without the review it came from.
Question: can a reader who sees only this sentence understand it: what it is about, and what happened or what the customer thinks?
- A plain statement of fact stands alone when its subject is clear, for example "The customer's burger at this KFC came with nuggets instead of fillet."
- It does NOT stand alone when it leans on something the reader cannot see: a word such as "it", "they", "there", "that" or "this" with nothing it refers to, a judgment with no subject (for example "Too slow."), or a reference to another part of the review.
Return JSON only, with two keys: "reason" (your reason, in your own words, in one sentence) and "stands_alone" (true or false)."""

# AI judge, questions 2 and 3 (notebook 05): does the opinion add nothing, and keep the review's meaning?
JUDGE_FAITHFUL = """You check one opinion written from a Google Maps review of a KFC restaurant. You get the review and the opinion. Answer two questions:
- "adds_nothing": true if everything the opinion says is in the review or made clear by it; false if it adds a fact, a judgment, a cause or a feeling the review does not give.
- "keeps_meaning": true if the opinion means what those words mean in the whole review; false if it takes words out of their context and changes their meaning, for example it reads sarcasm as praise, makes a softened complaint strong or a strong one soft, or changes who or what is judged.
Return JSON only, with three keys: "reason" (your reason, in your own words, in one sentence), "adds_nothing" (true or false) and "keeps_meaning" (true or false)."""
