# How the author breaks down reviews

These are the labelling rules of this project. They are the author's own: each one came from breaking down a review by hand.
The prompt (v11 to v14) and the made-up examples in `data/labels/fewshot_v14.json` follow this file.

The author breaks down each made-up example (prompt v11) by hand. This file keeps:
1. **Rules**: each decision the author makes, in the author's words where possible, with the example it came from.
2. **Breakdowns**: the author's own breakdown of each example, word for word.

The prompt and the examples follow this file. When the author's breakdown differs from the AI-drafted version (not published), the author's version wins.

## 1. Rules

### The order of questions (from w1)
1. Can the review be broken down? (more than one sentence or part)
2. Is there a compound comment inside a sentence (more than one thing, or more than one comment)?
3. Does the line hold several adjectives or comments that mean the same thing? (then they stay together)
4. Does the opinion carry one independent sense, read in the context of the whole review?

### Two stages (from w4)
1. **Whole review:** note the overall sentiment (from the rating: above 3 positive, 3 neutral, below 3 negative), then break the review "down to the core until they are unbreakable" into contextual, independent opinions.
2. **Each opinion, one by one:** aspect, aspect description, opinion, sentiment, reason (does it carry one independent sense in the context of the review? which word gives the sentiment?).

### Breaking down (from w4)
- Several adjectives or several things in one sentence are broken down: "Wings and fries were great" = wings great + fries great; "staff a bit slow" in the same sentence is a third opinion.

### Finding the aspect (from w1)
- Ask "what is judged?" (what is good? → the chicken).
- Then go up one level: "what is that?" (chicken → food).
- Or ask "what is related to this in a restaurant?" (taste → food) (w3).
- Use the general level as the aspect, because it can hold other items too (Food quality covers chicken, fries, ...).
- Each aspect has a name and a one-sentence description.
- The author's wording of an aspect can vary between examples. Keep one name and one description per aspect, chosen by meaning (the reasoning shows which aspect is meant). Current names:
  - **Food Quality/Taste**: "How the food tastes and its quality." ("great" about an item = it tastes great)
  - **Service Quality**: "Directly measures how fast, responsive, and adaptable the staff is (e.g., "The servers were quick on their feet during the Friday rush")." Speed, not the staff's behaviour.
  - **Unsure**: "The comment doesn't fit in any exact aspect."

### Sentiment from the stars (from w2)
- When the opinion does not say clearly what happened, use the rating: 3 = neutral, above 3 = positive, below 3 = negative.
- A softener such as "a bit" makes a complaint neutral: "staff a bit slow" = neutral (w4).
- Check the word first: is it a positive or negative word? If the word and the rest of the review do not tell, use the rating (w3: "interesting" with 2 stars = negative).

### Never out of context (from test review 116)
- Never judge a phrase or comment alone. Look at what comes before and after it.
- A vague word or feeling next to more text takes its meaning from that text: "Really disappointed. Not crispy at all. Looks like the chicken made at least 7 days ago" = disappointed with the chicken (Food quality), not Overall and not skipped.
- "Always keep in mind that they cannot take something out of context" (author, after history notebook 20). So: read in what the sentence makes clear even when a word is left out; keep the customer's own judgment words ("lazy"); a rhetorical line (sarcasm, an image such as "Colonel would be ashamed") stays with the point it supports; never guess a tone the words do not show.
- "Decomposition should take context into consideration. We have to look at the whole review as context for splitting them. In Rewriting, we don't add or remove info but we can write independent sense having the context into consideration" (author, after history notebook 21). So the context is the **whole review**, not only the nearby words, both when splitting and when rewriting.
- This replaces "a vague word next to more text is skipped". Unsure is only for a comment whose context does not tell what it is about (w2: the whole review is "Ihan ok").
- Test review 120: the refused campaign code + "Scam service. 0 customer service." = one opinion, Service, negative (confirmed).
- Test review 134 (card-only kiosk, could not order): proposed Ordering system, negative (not a price policy: the setup stopped the customer ordering).

### Comments that fit no aspect (from w2)
- A comment that does not say what it is about goes to the aspect "Unsure": "The comment doesn't fit in any exact aspect."
- This replaces the earlier rule "a vague word alone is an opinion on the whole restaurant" (confirmed by the author). The reason: such a comment does not say what it is about, so it fits no exact aspect.

### One opinion, several aspects (from w15)
- One opinion can belong to more than one aspect. Raw, pink chicken → Food quality/taste (negative) **and** Food safety (negative).

### Wishes (from w16) — replaces the earlier rule "a wish = something was not done (negative)"
- A wish has **no sentiment**. "It only remains as a wish."
- Wishes go to their own column, so we can see what customers ask for ("Wish they had popcorn chicken tho").
- A suggestion or request that shows something was done badly or was lacking is **not** a wish: write the fault, with its sentiment and aspect.
  - w5 "Maybe pack the fries better??" → the fries were not packed well (service, negative).
  - w14 "Fries need more salt" → the fries did not have enough salt (Food quality/taste, negative).
  - w21 "Please hire more staff!!" → there are fewer staff than needed (management, negative).
- A wish for something the restaurant does not offer, the customer's own wish, stays a wish with no sentiment.
  - w13 "would be nice like in Burger King" → wish. "KFC is different from BK. For a customer's wish, the brand wouldn't function like BK."

### Policies are skipped (from w13)
- A complaint about a restaurant policy is skipped: "No free refills indicate that the restaurant charges for refill. That means it's the policy of the restaurant. So, it cannot be given. So, it's skipped."

### Extras are not the order (from w21)
- Order accuracy is about the main order (the food). Napkins and straws are extras: not Order accuracy.
- Missing extras still have a sentiment (negative), so we can see that napkins are sometimes not given. Aspect: **Extras**.
- Aspect descriptions come from natural understanding, not from a list of items.
- Dips are part of the order ("when an order is placed, it comes with a dip. Sometimes a customer pays for it and sometimes don't. But either way it's part of the order"), so a forgotten dip is Order accuracy (w12).

### Writing the opinion (from w1)
- Plain, but clear on its own: the opinions are later searched one by one (RAG) to answer analytical questions, without the review. So say who and what (the customer, this KFC, the item) and keep the context the review gives (a Wolt delivery, after ordering, a birthday). Do not copy the review's short words: "Will come back" -> "The customer will definitely come back to this KFC" (author, w10).

## 2. Breakdowns

### w1 · 5★
> Best chicken in Helsinki, period 🔥

| Opinion | Sentiment | Aspect | Aspect description |
|---|---|---|---|
| The chicken is best in Helsinki | positive | Food Quality/Taste | How the food tastes and its quality. |

Reason (author's words): "First, can we decompose the review? No. Now, do we have any compound comments within a sentence? No. Because we have only one sentence and it talks about only chicken. Does this line contain multiple adjectives or comments that mean the same thing? No. Does our opinion convey one independent sense according to the context in the main review? Yes. Now, the chicken is the best here. If we ask what is good? Then the answer is chicken. If we ask what is chicken? Chicken is food. Why food? Coz Food quality can contain other categories. So, we have Food quality/taste as an aspect and the description says the same."

Quote: not given (taken as the whole review). Skipped: none named ("period" and 🔥 not mentioned).
Draft had: "The chicken at this KFC is the best in Helsinki." (same meaning).

### w2 · 3★
> Ihan ok 👍

| Opinion | Sentiment | Aspect | Aspect description |
|---|---|---|---|
| Quite okay | neutral | Unsure | The comment doesn't fit in any exact aspect. |

Reason (author's words): "First, can we decompose the review? No. Now, do we have any compound comments within a sentence? No. Does this line contain multiple adjectives or comments that mean the same thing? No. Does our opinion convey one independent sense according to the context in the main review? Yes. The independent sense doesn't tell us exactly what happens. So, we looked at the rating and mark the sentiment as neutral. Because on a 5 scale, we regard 3 as neutral and anything above 3 is positive and below 3 is negative."

Draft had: "The customer found this restaurant okay." (neutral, from "ok"); aspect would have been the whole restaurant.

### w3 · 2★
> Interesting taste 🤔

| Opinion | Sentiment | Aspect | Aspect description |
|---|---|---|---|
| The taste of food is interesting | negative | Food Quality/Taste | How the food tastes and its quality. |

Reason (author's words): "First, can we decompose the review? No. Now, do we have any compound comments within a sentence? No. Because we have only one sentence and it talks about only taste. Does this line contain multiple adjectives or comments that mean the same thing? No. Does the opinion convey one independent sense according to the context in the main review? Yes. The independent comment says it tastes interesting. So, what is related to taste in a restaurant? Food. So, Food quality/taste is our aspect. How does the food taste? Interesting. Is interesting a positive word? We don't know because the whole review doesn't say any other things about that. So, we look at the rating. The rating is 2 which is below 3. So, the sentiment is negative about food taste."

Draft had: "The food has an interesting taste." (negative, from the 2 stars). Same.

### w4 · 4★
> Wings and fries were great, staff a bit slow.

Overall sentiment: positive (from the rating, above 3).
How it was broken down (author's words): "We break down the comment to the core until they are unbreakable. Does it contain multiple adjectives? Yes. We have wings and fries that are great. Then staff is a bit slow in the same sentence."

| Opinion | Sentiment | Aspect | Aspect description |
|---|---|---|---|
| Wings were great | positive | Food Quality/Taste | How the food tastes and its quality. |
| Fries were great | positive | Food Quality/Taste | How the food tastes and its quality. |
| The staff was a bit slow | neutral | Service Quality | How fast, responsive and adaptable the staff is. |

Reasons (author's words):
- Wings: "Wings is part of Food. Wings were great. That means it tastes great. Does the opinion convey one independent sense according to the context in the main review? Yes. Great is a positive word. So, we mark the sentiment as positive."
- Fries: "Fries is part of Food. Fries were great. That means it tastes great. [...] Great is a positive word. So, we mark the sentiment as positive."
- Staff: "Does the opinion convey one independent sense according to the context in the main review? Yes. We have one independent comment about staff after the food in the same sentence. The staff was a bit slow. It was not about the staff's behaviour. "Slow" or "Fast" is related to speed. "A BIT" is a neutral phrase. So, we mark the sentiment as neutral."

Draft had the same three opinions, but "The staff were a bit slow" as **negative**. The author's "a bit" = neutral wins.

### w5–w9 · approved by the author ("You got em correct")
Breakdowns as drafted (not published), with the draft's choices for the open points accepted by the author:
- w6: "screen said ready, nobody put it on the counter" → Waiting time.
- w7: "Bit pricey tho, 13€ for a meal is a lot" → Price & value, neutral ("bit" softens the whole price opinion).

Rules these confirm:
- Food that arrives cold or soggy by delivery → Delivery & takeout; a suggestion about packing → Delivery & takeout, negative.
- "fine" is neutral, like "ok".
- A verdict with several separate things is broken to the core (w9: disgusting / no soap / no paper / wet floor = 4 opinions).
- Exclamations that repeat a number ("FORTY.") and sarcastic questions that only show anger are skipped.
- A comparison is written about this KFC; the customer's guess about a cause is kept with the opinion.
- Crowding → Place & atmosphere.

### w10–w23 · checked by the author
- w10–w14: "mostly right"; the fix was that opinions must stand alone (see Writing the opinion).
- w15–w23: right, except: w15 raw chicken → Food quality/taste + Food safety; w16 popcorn chicken → wish, no sentiment; w21 napkins and straws → extras, not Order accuracy, negative.

### Decisions after history notebook 19 (prompt v11 on the 16 check reviews)
- Waiting for a takeaway order is **Service** (how fast the staff work), not Delivery & takeout. Delivery & takeout = how delivered food arrives.
- No free ketchup or dips, so the customer brings their own (check review 10) = **Extras, negative**, not a policy to skip. (The difference from free refills: refills only ask the restaurant to work like another brand; missing sauces leave the customer without something that comes with the meal.)
- Fixes agreed: never leave out a comparison given as background (review 9); do not join different problems because they share a sentence or a feeling (reviews 12, 81); an action caused by a problem goes with that problem (review 136).
