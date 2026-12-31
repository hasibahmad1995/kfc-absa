# The project story

What I built, what failed, how I fixed it, and what is still open.
Every number here comes from a saved notebook (named in brackets), so it can be checked.
"Notebook 02" is one of the eight main notebooks in `notebooks/`. "History notebook 17" is on the [`history` branch](https://github.com/hasibahmad1995/kfc-absa/tree/history/notebooks/history), under its original number.

---

## In one minute

I took 225 Google Maps reviews of one KFC in Helsinki.
I wanted to know what customers praise and what they complain about, not just the star rating.

An AI model reads each review. It breaks the review into small opinions. Each opinion gets:

- the customer's exact words (a **quote**), so it can be checked against the review;
- one or more topics from a fixed list of 15 (Food, Service, Order accuracy, ...);
- a feeling: positive, negative or neutral.

The first versions failed in clear ways. The AI invented too many topic names. Its opinions lost their context.
I fixed this step by step, over 14 versions of the instructions. The rules for splitting a review are my own.

Then I tested whether the rules were worth it. I compared them with a plain, short instruction.
On topic and feeling, the plain instruction was almost as good (F1 0.86 against 0.90; the gap is not proven).
But only the rules gave opinions with exact quotes that make sense when read alone. That is what the next step needs:
a database that can be searched by questions.

The full run on 225 reviews cost $0.32.

Then I put the opinions into a database and built two ways to ask questions:
text-to-SQL for counting questions, and RAG search for "what do people say" questions.
Search runs in Elasticsearch, with keyword search, vector search, a merge and a reranker.
All code has tests that run with one command.

---

## Chapter 1. Getting the data

**Goal.** Collect all reviews of one restaurant.

**First try: a free browser scraper (Playwright).** Google showed a signed-out browser only 5 of 1,439 reviews.
Then it asked to sign in. Signing in from a script breaks Google's terms. So I stopped.
I wrote up the test with screenshots: [`scraping-with-playwright.md`](scraping-with-playwright.md).

**Solution.** A paid API (SerpApi). It gave 225 reviews, from November 2021 to September 2026.
111 of them are one-star.

**Cleaning.** One row per review. Text normalised, language detected. The reviewer's name is dropped.
This code is in `src/kfc_absa/` with tests. The cleaning rules come from standards (Unicode categories), not from reading the data.
[notebook 01]

**Solved.**

---

## Chapter 2. Let the AI find the topics (failed)

**Idea.** Do not give the AI a topic list. Let it find the topics in the data.

I tried two ways on 10 practice reviews:

- **Method A:** the AI keeps a running list of topics. For each review, it reuses a topic or adds a new one. [history notebook 02]
- **Method B:** the AI names each opinion freely. Then similar names are grouped by meaning (embeddings and clustering). [history notebooks 03, 05]

**A first check on the 25 test reviews** [history notebook 04]:

| | Method A | Method B | Person |
|---|---|---|---|
| Opinions found | 88% | 93% | |
| Topic names | 21 | 33 | 15 |

**What went wrong.**
- The AI made many narrow names, so the same thing had different names.
- Clustering joined names because they shared a word, not because they meant the same thing.

**Second try: topics with a one-line description** [history notebooks 06, 07].
Each topic got a name and a description, and the AI filed each opinion by the description.
I ran this on all 225 reviews: 887 opinions under 32 topics plus "overall" [history notebook 07].

**What went wrong.**
- The opinions lost their context. "Calling this fast food is inaccurate" no longer said that the order was slow.
- "Overall" became a place for anything that did not fit.
- Invented examples in the prompt did not fix this [history notebook 08].

**What I learned.** Topic names made by the AI are not stable. A person must own the topic list.

---

## Chapter 3. Teach the model my rules (14 versions)

**Idea.** I broke real reviews into opinions by hand. I wrote down every decision as a rule.
The rules then went into the instruction for the model (the **prompt**).

My main rules ([`labelling-rules.md`](labelling-rules.md)):
- The whole review is the context. Never judge a phrase alone.
- Break a review down to the core: one opinion judges one thing in one way.
- Rewrite each opinion so it makes sense alone. Add nothing. Remove nothing.
- Quote the customer's exact words.
- A wish ("wish they had popcorn chicken") has no feeling. It goes on its own list.

**Things that failed on the way, and the fix for each:**

| Problem | Fix | Where |
|---|---|---|
| Opinions lost their context, so the topic step had to guess | Two steps: first break the review down with the whole review in view, then file each opinion | history notebook 09 |
| Two opinions kept in one sentence, meaning added ("indicating very slow service"), "The customer says" in front of every opinion | My breakdown steps written out, each with an example from my own breakdowns; add nothing; mention the customer only for what they did or felt | history notebooks 10-12 |
| One call never finished and used most of the money of its run ($0.60 for 16 reviews) | A cap on the answer length, a retry, and a log of failures | history notebook 13 |
| A rule with a list of things to keep ("numbers, items, times") was read as "keep every word" | Rules by meaning, never lists. A list reads as the only things that count | history notebook 14 |
| Real reviews were used as examples in the prompt | Made-up reviews in the same style. I broke each one down by hand | history notebook 19 |
| The model invented topics again | My fixed list of 15 topics. One opinion can have more than one topic (raw chicken = Food and Food safety) | history notebook 19 |
| A phrase was judged out of its context | The whole review is the context for every split and every rewrite (prompt v14) | history notebooks 21, 22 |

**Choosing the model** [history notebook 17, same prompt, 16 check reviews]:

| Model | Exact quotes | Cost per review | Note |
|---|---|---|---|
| GLM-5 | 100% | $0.027 | 2 reviews got no answer |
| gpt-oss-120b | 97% | $0.001 | most rule mistakes when I read the output |
| GLM-5.3-Flash | 100% | $0.0025 | fewest rule mistakes when I read the output |

I chose GLM-5.3-Flash.

**Final run, prompt v14 on all 225 reviews** [notebook 02]:
- 225 of 225 reviews answered.
- 792 opinions (3.5 per review), 6 wishes, 50 parts left out with a reason.
- Every quote is word for word in the review.
- Cost: $0.32.

**Solved:** opinions that stand alone, with exact quotes, under a fixed topic list.

---

## Chapter 4. More detail below the topic (set aside)

**Goal.** "Food, negative" is too broad. I want "Food, chicken, doneness, negative".

**Try 1: merge the model's free sub-topic names by their description** [history notebooks 24, 25].
457 names became 190 groups. But Food mixed things (wings) with qualities (temperature). Failed.

**Try 2: let a score pick how many groups** [history notebook 26].
The score (silhouette) picked the finest cut: 339 groups. Far too many. Failed.

**Try 3, my idea: build the detail from the opinion's own adjective** [history notebooks 27, 28].
"The wings were very dry": the thing is *wings*, the word is *dry*, the quality is *moisture*.
This is close to a known method (aspect-sentiment triplets). The model reads the opinion together with the review.
Result: Food has 23 things and 17 qualities. Cost: $0.10.

**Not solved yet.**
- No person has checked these labels.
- A few look wrong. In review 7 (pink chicken, and the manager blamed the marinade), the Management row got chicken > "doneness". Doneness is about the food, not about management.

**Decision.** I keep the analysis at the topic level for now. Later tries below the topic are in history notebooks 34-40.
Sub-aspects can come back as an extra table if the search tests show a need.

---

## Chapter 5. Is it any good? (evaluation)

**Score on the 22 blind test reviews** [notebook 03].
I labelled 25 test reviews by hand. 3 of them shaped the rules, so only 22 are scored.
Topic + feeling: F1 0.89. The range is 0.81 to 0.95 (bootstrap, 2,000 draws).

**But a score alone means little. So I compared with a plain prompt** (no rules, no examples) [history notebook 30, notebook 04].
Each set-up ran three times:

| | Plain prompt | Rules only | Rules + examples |
|---|---|---|---|
| F1, average of 3 runs | 0.86 | 0.86 | 0.90 |
| Cost for 225 reviews | $0.03 | $0.58 | $0.35 |

- The 0.04 lead is **not proven**: its range runs from -0.03 to +0.12. 22 reviews are too few.
- Rules without examples did not help, and cost the most.
- The model is not fully repeatable. All three runs agreed on only 13-15 of 25 reviews.

**What the rules are really for** [history notebook 32, notebook 05]:

| | Plain prompt | Rules + examples |
|---|---|---|
| Opinion has the exact words | 0% | 100% |
| Opinion makes sense alone | 63% | 99% |

This is the real gain. The opinions will be stored and searched one by one, without the review.

**Can the AI judge be trusted?** A second AI model checked "makes sense alone" and the other questions.
I answered the same questions on 30 opinions, blind (I did not know which set-up or what the judge said).
- The judges agreed with me on 90-100% of items. When we disagreed, the judge was stricter.
- I found no bad opinion in the 30. So the check cannot show how well the judge catches bad ones.

The full write-up: [`rules-eval.md`](rules-eval.md) ([PDF](rules-eval.pdf)). Cost of the whole evaluation: $0.38.

---

## Chapter 6. One database for everything

**Goal.** One file that both counting questions and search can read.

**What is in it** (SQLite, `data/processed/kfc_absa.db`) [notebook 06]:
- 225 reviews, 792 opinions, 15 topics, 819 opinion-topic links (an opinion can have more than one topic);
- one vector per opinion (first 384 numbers from a small embedding model, `all-MiniLM-L6-v2`; since the RAG tests, 1,024 numbers from `BAAI/bge-m3`; both run on my computer for $0);
- a keyword index of each opinion and its quotes.

**Checks in code.** Every count in the database equals the same count in the source files. The vectors read back unchanged.
One review (171) has no opinions; it is shown in the notebook.

**What I left out.** Google also gives extra fields, such as order type, price and meal type.
Most reviews leave them empty (order type: 70 of 225), so groups would be too small to compare [notebook 01].

**Counting rule.** A review is counted once per topic and feeling. Two negative staff opinions in one review count as 1 negative.
One positive and one negative staff opinion count as 1 positive and 1 negative, so no complaint is hidden.
This rule is in code with tests (`src/kfc_absa/review_counts.py`).

**Solved.**

---

## Chapter 7. Counting questions: text-to-SQL

**Goal.** "How many reviews complain about waiting?" must get an exact number. An AI reading text cannot count reliably; a database can.

**How it works** [notebook 07]:
1. The model gets the tables, what each column means (a "semantic layer"), and the topic list.
2. It also gets the 3 checked example questions closest in meaning to the new question, each with its correct SQL.
3. It writes a SQL query. Code checks it before it runs: only reading is allowed (no DELETE, DROP, UPDATE), only known tables,
   and a row limit is added.
4. If the query fails, the model gets one chance to repair it.

**Test questions.** 13 questions, each with SQL I checked by hand. None of them is also an example in the prompt.

**Percentages count reviews.** The rule I set earlier: count each review once per topic and feeling, so one customer who complains twice counts once. The definition the model reads still counted opinions, and so did the correct SQL of one test question. Both now count reviews: "What share of Service opinions are negative?" went from 73.0% (146 of 200 opinions) to 74.0% (94 of 127 reviews) [notebook 07].

**The test run.** The model wrote a correct query for all 13 questions, each on the first try, so the repair step never ran. For "How much money does this KFC make?" it wrote no query and said the data has no sales figures. The run cost $0.0042 [notebook 07].

**What is not right yet.** Only the query is scored, not the sentence written from its result. Two sentences lose part of the question: "What share of Service opinions are negative?" gets "74.0% of Service opinions", although the number counts reviews, and "How many 1-star reviews mention Cleanliness?" gets "12 reviews mention Cleanliness", without "1-star". I added one rule to the answer prompt: "Do not leave out any important keyword of the question." It did not help: question 10 became just "12 reviews", and question 3 still said "opinions". Then I decided to send the query along with the result, which is also how LangChain and LlamaIndex do it. The first try (v3) kept every condition but explained the query in database words ("joined to opinion_topics"). The second (v4) says what was counted in plain words: "12 reviews with 1 star mention the topic Cleanliness." Question 3 is only half fixed: the counts are named as reviews, but the sentence still ends with "of Service opinions". v4 is now the default; it takes about half a second more per answer than the first prompt. The final test will check the sentences again. 13 questions is also a small test.

---

## Chapter 8. "What do people say?" questions: RAG search

**Goal.** For a question like "Were the fries cold?", find the opinions that answer it. Later, a model writes the answer from them.
The opinions are already small, standalone pieces with exact quotes, so they need no further cutting ("chunking").

I built search one step at a time and checked each step on the same four questions before adding the next [notebook 08].

| Step | What it does | What it fixed | What stayed wrong |
|---|---|---|---|
| 1. Keyword search (BM25) | Finds opinions with the question's words; "waiting" also matches "waited" | | Misses the same idea in other words |
| 2. Vector search | Finds opinions with a similar meaning | Found "waited almost an hour" and "soggy" fries | Put a **nice** cashier 1st for "rude cashier" |
| 3. Merge (reciprocal rank fusion) | Joins both lists by rank | Keeps the best of both lists | Cannot fix what both get wrong |
| 4. Reranker | A model reads the question and each opinion together | The nice cashier and the cold burgers are gone | "The fries were fresh" is still 4th for cold fries |

**Choosing the reranker.** A smaller common reranker still ranked the nice cashier 1st, so I chose `bge-reranker-v2-m3`.

**Moving search into Elasticsearch.** First, steps 1 and 2 ran inside SQLite, comparing the question with every stored vector.
Then I moved them into Elasticsearch, a search engine used in production, with an HNSW index for vectors.
HNSW finds the closest vectors without checking every one, so it stays fast with millions of opinions.
I compared both versions on the four questions:
- vector search: the same 10 opinions in the same order;
- keyword search: 6 to 9 of the same 10 (the two engines clean words differently);
- after the merge and the reranker: the same top 5.

**Diverse results (MMR).** Many opinions repeat the same point. MMR picks results that are relevant but different from each other.
It is built and tested [notebook 08].
On the first trial it let in off-topic opinions, such as "the wings were tasteless" for "Were the fries cold?".
The reranker's best score ranged from 0.12 to 0.97 across the four questions, so I rescaled it per question; that kept the results mostly on topic.
Four questions cannot decide it, so MMR stays off until the test questions can measure it.

**Filters.** A filter limits search to a group: topic, feeling, stars, date, or review ids found by SQL [notebook 08].
The filter runs inside both searches, before ranking. This matters for vector search:
with the filter "delivery, positive", filtering the top 10 afterwards left 0 opinions, while the filter inside the search found both that exist.
SQLite and Elasticsearch kept exactly the same opinions for all 8 filters I tried.
One finding: stars are not feelings. A 1-2 star review can still praise the staff,
so "complaints" needs the feeling filter, and a question like "what do unhappy customers say?" needs asking back.

**The written answer.** A model (GLM-5.3-Flash) reads the question and the top 10 opinions and writes a short answer.
After each point it puts the id of the opinion that supports it, so every point can be checked against the customer's own words [notebook 08].
Code checks that every cited id is one of the 10; it caught one id that the model listed but did not use.
The first prompt answered 4 of 6 questions well and said "not found" for "What is the capital of Finland?".
Two answers were misleading. "Were the cashiers rude?" got "No", although three of its opinions said the staff were rude.
And a search limited to 4-5 star reviews was answered as if it covered all reviews, because the model was not told about the filter.
I wrote a second prompt that fixes both, but I did not test it on the same questions: they were used to make the fix, so they cannot show it works.
Both prompts will be compared on new test questions, including questions the reviews cannot answer.
The search always returns its top 10, even for a question about Finland, so I will also add a minimum reranker score, chosen on those test questions.

**Testing search and answers on test questions.** I wrote 34 test questions before searching for any of them [notebook 09].
Some the reviews answer, some they cannot (for example "What is the capital of Finland?"), and some ask for counts.
An AI (Claude Haiku) marked which found opinions really answer each question; I checked 30 of its marks blind and agreed on 22 of the 25 I could decide.
The tests decided seven things:
- **Embedding model: BGE-M3.** It equals MiniLM on English questions, but on the same question in Finnish MiniLM found none of the right opinions, while BGE-M3 found 7 of the same 10.
- **MMR: off.** It lowered recall, and the top 10 already come from about 9 different reviews.
- **No minimum reranker score.** Many right opinions score near 0, so any minimum that removes the off-topic questions also empties answerable ones.
- **No extra "is it enough?" check.** The answer prompt alone already said "not found" on every question the reviews cannot answer.
- **20 opinions, not 10.** The answers cite many more right opinions (214 vs 127).
- **Normal answer length.** A shorter answer that had to start with "yes, no, or mixed" (Claude's wording of my idea of short answers with truthful reasoning) pushed one answer into an unsupported "No".
- **Prompt v3.** My principle: no claim without a reason. The model first lists its points, each with the opinion ids and one sentence on why, and only then writes the answer.
  On 18 new questions, kept apart so the prompt was not fitted to them, v2 and v3 were equal on "found" / "not found" (18 of 18) and on right opinions cited (96 vs 95 of 99).
  v3 claimed more than the opinions show in 1 of 15 answers, v2 in 3 (for example, "a vegetarian menu would include vegan options").
  The gap is small, so the main reason for v3 is that every claim now shows its reason.

A third test used 48 questions written by another AI (DeepSeek V4.1 Flash), which never saw the reviews. It wrote them as six kinds of people who might ask: a restaurant manager, a regional manager, a marketing person, a possible customer, a quality and food safety manager, and a staff trainer.
Here v3 cited more of the right opinions (334 vs 312 of 447), but claimed more than the opinions show a little more often (14 of 40 answers vs 10 of 41).
Neither difference is proven: for both, the middle 95% of 10,000 bootstrap rounds includes 0 [notebook 09].
v3 stays because it is not worse and every claim shows its reason.
Most claims that went too far came from "most" and ranking questions. They need counting, so the planner will send them to text-to-SQL.

One more lesson: the AI grader is not a reliable judge of "is every sentence backed?". It saw only the opinions an answer cited at first, so it flagged true sentences about the others; even with all the opinions it disagreed with a second check on 7 of 16 answers. Its "claims too much" flags held up, so the decisions rest on those and on code checks.
The RAG tests in notebook 09 cost $0.317; with the candidates test below, $0.363 [notebook 09, section 12].

**Switching to BGE-M3.** The database and the Elasticsearch index now hold BGE-M3 vectors. SQLite and Elasticsearch still give the same top 10 [notebook 08].
The MiniLM vectors are kept, so the earlier MiniLM steps re-run with the same results.

**How many opinions the reranker reads.** The search hands its top 30 to the reranker, which keeps the best 20 for the answer.
I asked where 30 came from: it was set early, when the answer got only 10 opinions, and never tested.
So 20, 30, 50 and 100 were compared on 71 questions: how many right opinions reach the final 20.
Opinions that only the bigger sizes bring in had no labels at first, which made the bigger sizes look worse; they were labelled before the comparison.
50 brought 701 right opinions against 667 for 30 (+34, 95% range +1 to +66). 100 was not clearly better than 50 (range -5 to +42).
The rule: take the smallest size that is clearly better than the one below it, so 50.
I checked 30 of the new labels blind and agreed on 19 of the 22 I could decide. All 3 disagreements were the labeller saying "yes", so the real gain is likely a bit smaller [notebook 09, section 13].
The reranker now runs on my laptop's graphics card: 50 candidates take under half a second.

**The planner: a model sets the filters.** Until now the filters were set by hand. I asked why they were not set by an AI from the question. The planner reads the filter choices from the database (topics, feelings, stars, dates), a model picks filters in a fixed reply shape, and code drops any filter whose words are not in the question [notebook 10].
Tested on the 100 RAG questions, the first count looked like a tie (790 against 784 right opinions in the final 20). But the filtered searches had found many opinions nobody had labelled, and those counted as wrong. After labelling them, filters gave 1099 right opinions against 829 with no filter (+270, 95% range +200 to +344).
Two causes made some questions worse. A topic can be narrower than the question: "Was the delivery late?" got the topic Delivery & takeout, which holds 4 opinions. Now, if a filter leaves fewer than 20 opinions (the number the answer reads), the topic is dropped and date, stars and feeling stay. The other cause is a feeling filter on a "was it good or bad?" question. A rule against it was tried and not taken: it was applied wrongly and gave fewer right opinions.
I asked why the model thinks before it answers, since thinking costs time. This model cannot turn thinking off, so "low" was compared with the default "max": the same right opinions, about 3 times faster (2.0 against 6.4 seconds per question).
The same test showed that the planner gives different filters on about 1 in 4 questions when the same prompt runs again, even at temperature 0. A seed or a majority vote would only reduce this. I asked why not simply cache, so the replies are now saved in Redis: the same question always gets the same filters, with no model call.
I also worried that we were tuning everything on the same 100 questions. So these checks only show that each fix does what it should; one final test on new questions, after the whole question path is built, decides.

**The router: which path answers a question.** My design: a question can need opinions, numbers, both, or neither, and SQL can back up an opinions answer even when no number is asked. "In reviews from 2024, what service issues appear most?" needs both: "appear most" is a count, which the search cannot give because it returns only 20 opinions, and "what issues" needs what customers said. A model picks the route in a fixed reply shape with a reason; for "both", the database answer and the opinions answer are shown one after the other [notebook 11]. It is built and tested in code, but not yet run with the model. Each part gets its own test first: text-to-SQL on its 13 questions, the router on questions with the right route marked.

**The decomposer: one message, many questions.** Users do not always ask one clean question. A message can hold several questions, a follow-up to an earlier one ("What about 2024?"), a question whose second half needs the first half's answer, junk, a trick that tries to change the task, or something the reviews cannot answer. So a model first splits the message into stand-alone questions. A part that needs another part's answer is marked and runs after it. An unclear part waits while the model asks me back about it; the clear parts still run. I found no published study that answers the clear parts while asking about the unclear one, so this design is mine and had to be tested [notebook 12].
I asked why the project used no framework so far. From here on, new parts use LangChain, and LangGraph will wire the whole flow. The decomposer is the first part built this way.
Another AI (DeepSeek) wrote 160 test messages with the split each one should get. Its first set looked real in form but not in content: 8 of 52 asked about vegan food and only 1 had a date. So it got a second brief with the kinds of people who would use this, and a third for the cases both sets missed. I checked the expected splits and changed 4.
Prompt v2 dropped every trick (20 of 20), but 9 follow-ups failed: the earlier chat questions were numbered like the parts, so the model pointed at them. Prompt v3 lists them without numbers and states each rule by its meaning only. I had rejected a version with example word lists ("it", "that", "the place"), because a list fails on words nobody listed. v3 used the safety net 0 times out of 160 (v2: 10), at $0.02 per run.
It still rarely asks back about "it" or "the place": 8 messages were not asked back that should have been. The prompt says the reviews are of one restaurant, so the model takes "the place" to mean it. A prompt rule alone did not fix this. These numbers come from the same messages the fixes were made on, so they look better than they really are.
My next idea: search first, and ask back when the matching reviews are weak or scattered. I later found a 2022 paper that does almost this (Arabzadeh et al., references.md). Weak matches can also mean the reviews never mention the topic (parking), and then the answer should say so instead of asking. It is tested before it is trusted.

**Search first, then ask back (notebook 13).** The search's own numbers split questions the reviews can answer from those they cannot only weakly (69% at best), and they do not show a vague question at all: "Is this place good?" scored higher than clear questions. So no score line can decide when to ask back. I designed a loop on LangGraph instead (low score, ask back, reply, search again, at most twice) and then a classifier that says whether a question is clear or vague before the search.

**My line between clear and vague.** I labelled questions by hand until a pattern showed: a question is clear when it points to something the data records (a topic, a good or bad feeling, the stars, a time) and each word points to one thing; it is vague when nothing does, a word points to more than one thing, or it leans on something said before ("what about the service", "is the training working"). Checked on my 30 labels, the definition agreed with 28. The two left, "vibe" and "biggest issue", stay vague: I do not know what those words mean here. A person finds some words of a kind clear and others not, and a rule cannot hold that. So the definition guides; my labels decide. I then checked all 217 questions DeepSeek wrote, in chat forms on my phone: DeepSeek agreed on 201.

**The question back.** For a vague question the system asks one question back. I read all 75 of version 2: it asked "which restaurant?" although there is one, guessed what "it" meant, and wrote "food (7 reviews)" from a count of the best 10 results. The database now keeps each review's restaurant, and version 3 fixed all three.

**The classifier learned the wrong thing.** Three scikit-learn models on the BGE-M3 vector of each question scored 0.91 on DeepSeek's test half. On the first 20 questions I labelled the best got 12 right: it called "how are the fries" vague. DeepSeek's clear questions were 8 words long on average, its vague ones 4 to 5, so the model learned length. Claude wrote 160 more questions with both kinds at every length: 13 of 20. The vector is made to find the same topic, and it does not catch the one word that makes a question vague. A test from the same writer hid this; those 20 questions showed it. Then SetFit: BGE-M3 itself was trained on my labels, with pairs of questions. It is too big to train fully on my laptop's 8 GB graphics card, so its own 568 million numbers stayed frozen and only 0.8 million LoRA numbers were trained (37 minutes, $0). It learned the training questions by heart, and on the 20 check questions it got 14 right. Three tries with small models, 12 to 14 of 20: a small model does not yet tell "how's the chicken" (clear) from "how's the vibe" (vague).

**A model with my definition.** GLM, the decomposer's model, got my definition as a prompt (Claude's wording, no word lists, no labelled question). Version 1 called 14 company-only questions vague ("customer reviews do not record this"). My point: nobody knows what the reviews hold before the search, and the search can say so later. Version 2 says that, and got 99 of 108 questions it was not fixed on (92%). To save an AI call, I chose not to make it a separate step: my definition went into the decomposer's prompt.

**The decomposer with my definition (notebook 12).** Version 4 matched the separate check (98 of 108) but asked "which restaurant?" twice as often on clear questions: Claude had changed "one restaurant" to "the company's restaurants" without naming them. Version 5 gets the names from the database and asks only when there is more than one. On the 160 decomposer messages it is the best so far (146 asked back right; v3 143), and 99 of 108 on clarity. It is the default now. It still misses some short vague questions ("how is it").

**The whole flow (notebook 14).** LangGraph joins the parts: decompose, run each clear part (router, then the numbers or opinions path), join the answers into one reply in code (no extra AI call), wait for the user when a part is unclear, rewrite that part with the reply, and check it again, at most twice. The answered questions are kept as the chat's history for follow-ups. Tested offline with fake models; one demo chat with real models waits for my OK.

---

## Chapter 9. Automatic tests

The code in `src/kfc_absa/` has tests that run on small made-up data, with no paid model calls.
They run with one command, `pytest`. The search tests also run against Elasticsearch when it is running.
I also set up GitHub to run all tests on every change, and it passed.
Later, a billing lock on my GitHub account stopped every run before it started, so I removed that setup.
It is saved in the project history and can come back when the lock is fixed.

---

## What is solved, what is not

| Solved | Not solved yet |
|---|---|
| Data collection, and why the free way does not work | The rules' gain on topic + feeling is not proven (test too small) |
| Opinions with exact quotes, 100% | The model gives different answers run to run |
| Opinions that make sense alone (99%) | Did the model find *every* opinion in a review? Not checked |
| A fixed topic list, with more than one topic per opinion | No detail below the topic (set aside, chapter 4) |
| A cheap model ($0.32 for 225 reviews) | The judge check had no bad items, so kappa cannot be computed |
| An evaluation with a baseline, three runs and ranges | Only one person labelled the test set |
| A SQLite database with vectors and a keyword index [notebook 06] | Text-to-SQL answer sentences can drop part of the question; only 13 test questions [notebook 07] |
| Search in Elasticsearch: keyword, vector (HNSW), merge, reranker, filters, a written answer with checked citations [notebook 08] | RAG tested on 34 + 18 questions, but labelled by an AI and checked by one person [notebook 09] |
| Text-to-SQL: 13 of 13 test queries right [notebook 07] |  |
| Tests for all code, run with one command | The router (SQL, RAG, both or neither) is built but not yet run with the model [notebook 11] |
| A decomposer that splits messages, drops tricks and asks back about unclear parts; safety net 0 of 160 [notebook 12] | The decomposer rarely asks back about "it" or "the place"; tested only on the messages the fixes were made on |

---

## The router test

The router decides how each question is answered: by counting, by searching opinions, both, or "neither".
I built the router, so I did not mark its test answers. DeepSeek and Qwen marked them blind. I settled the cases where they disagreed.

The first check showed a flaw. "Neither" asked the model to guess what the reviews hold. Nobody knows that before searching. So "neither" now means only a question not about the restaurant. And when the router says "neither", the search runs anyway.

On 40 new questions, the router got 38 right. The safety net then rescued a question all three AIs had turned away.

## No guessing: the rewrite check

The flow asks the user back when a question is unclear. On 17 test messages it was right 15 times. The 2 misses were not
asked back: they were filled in. "What's the trend?" became a trend "over time". "How are things at this location?" became "overall".

My rule: guessing what a question leaves open is strictly not allowed. The answer step already cites its sources and says "not found".
But this guess happened earlier, when the decomposer rewrote the question.

**Prompts first.** I asked for the decomposer to keep to the user's words the way the opinion prompt keeps to the review. Prompt v6
wrote a short "why" first and said "add nothing". It joined two questions into one part, so v7 also says the parts together keep the
whole meaning. On 40 new messages written by another AI, v7 split all 40 right. It still filled in 7 that should have been asked back.

**A second call.** One call that both rewrites and judges missed it. So a small second call has one job: list what the rewrite added
to the user's words. If anything was added, the part is asked back. On the 40 new messages, the missed asks fell from 7 to 3.
I marked its 25 flags by hand: 21 were right.

**Two surprises.**
1. The check saw each part alone. "To fix the complaint from part 1" looked made up, because it could not see part 1. Version 3
   also gets the other parts.
2. The check was not steady. Two runs of the same prompt shared only about half their flags, at temperature 0. So most of the
   differences between my prompt versions were chance. A majority vote of 3 runs, all at once, fixed most of it: 143 of 160 right,
   for about 0.6 s more than one check. Writing a reason first did not help.

The vote is now the default and is wired into the flow. A message takes about 5.3 s (median), against 3.3 s without the check.

## What I learned

1. **Test the free option first, and write down why it fails.**
2. **A person must own the topic list.** Names made by the AI drift.
3. **Write rules by meaning, not as lists.** A list reads as the only things that count.
4. **Read the outputs.** Exact quotes were 100% while the opinions were still wrong in meaning.
5. **Compare with a baseline.** A plain prompt was almost as good on the headline score. The rules paid off somewhere else.
6. **Run more than once, and give every score a range.**
7. **Check the AI judge against a person.** And put weak items in the sample, or the check proves little.
8. **Control the cost.** A cheap model, answer caching, length caps and a spend limit per run.
9. **Build the standard parts, then compare them with the simple version.** Elasticsearch gave the same results as SQLite, so the move is safe and ready for more data.
10. **Look at the numbers before combining them.** The reranker's scores and the similarity scores were on different scales, and that is why MMR failed at first.
11. **Test a fix on questions it was not made on.** Prompt v3 was judged on 18 new questions, not on the ones that showed v2's mistakes.
12. **Don't let a model guess what the data holds.** The router sent "how many KFC restaurants are there in Finland?" to "no answer". All three AIs agreed. A safety net that searches anyway found a customer saying it is the only KFC in Finland.
13. **Measure how much a model disagrees with itself before comparing prompts.** Two runs of the same check shared only half their flags, so my first prompt comparisons were mostly chance.

---

## Next

1. Query rewriting (until then, a part that needs an earlier answer gets it as plain text).
2. The final test of the whole system, on new questions, with the rewrite check on.
3. A pipeline that takes in new reviews, and an API to ask questions.
