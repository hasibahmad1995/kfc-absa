# Do the rules help? An evaluation of the extraction prompt

_KFC Itis reviews, aspect-based sentiment analysis. Date: 2026-12-02. Evidence: notebooks 04 and 05, history notebooks 30 and 32 (on the history branch)._

## 1. What the experiment is about

An AI model reads each restaurant review. It breaks the review into separate opinions. For each opinion it says what the opinion is about (a topic from a fixed list, such as Food or Service) and whether it is positive, negative or neutral.

To get good answers, the author wrote a long set of instructions for the model (the **rules**) and 25 worked examples (the **examples**). This took many rounds of work. The question is: **are the rules and examples worth it?**

**Why we did it.** Before this experiment there was one score for the final set-up (F1 0.89) and nothing to compare it with. So nobody could say whether the rules made the model better. There are three reasons to find out:

- **Cost.** The rules and examples make every call longer. If they add nothing, a cheaper set-up is enough.
- **The next steps.** The opinions will be stored and searched one by one. The set-up chosen here is the one used for that.
- **Showing the work.** A before-and-after comparison shows what the rules changed, and what they did not change.

A score means more next to a starting point. So the final set-up is compared with a short, plain instruction that has no rules and no examples (the **baseline**). Two things are tested:

- **Topic and feeling.** Does each set-up find the right topics with the right feeling?
- **What the rules were written for.** Does each opinion come with the customer's exact words, make sense when read alone, and say only what the review says?

## 2. The data

- **Reviews:** 225 Google Maps reviews of KFC Itis, Helsinki, from November 2021 to September 2026, collected through SerpApi. Stars: 111 one-star, 28 two-star, 17 three-star, 20 four-star, 49 five-star.
- **Test reviews:** 25 reviews set aside and labelled by hand. The labels were first drafted with AI help, then reviewed and corrected by the author, who also set the labelling rules. 22 of them were never looked at while the rules were written (the **blind** reviews); all scores use only these 22. The other 3 (116, 120, 134) were looked at, so they are left out.
- **Topics:** a fixed list of 15: Food, Food safety, Service, Order accuracy, Menu & portions, Price & value, Ordering system, Cleanliness, Place, Location, Delivery & takeout, Management, Extras, Overall, Unsure.
- **Examples in the prompt:** 25 made-up reviews written in the style of real ones. No real review is in any prompt.

## 3. Method

### 3.1 The three set-ups

All three use the same model and settings. Only the instruction changes.

| Set-up | What the model gets | Instruction length |
|---|---|---|
| Baseline | One short instruction and the topic list. No rules, no examples. | 388 tokens |
| Rules only | The author's full rules (prompt v14). No examples. | 1436 tokens |
| Rules + examples | The author's rules and the 25 examples. The final set-up. | 9851 tokens |

A token is a piece of a word; 1,000 tokens are about 750 English words. Model: GLM-5.3-Flash through OpenRouter, always the same provider (z-ai). Thinking on. Temperature 0, which asks for the most likely answer each time. The answer must be JSON, at most 32,000 tokens.

### 3.2 Part 1: topic and feeling

**One label** is a (topic, feeling) pair in one review, for example (Food, positive). A pair counts once per review, even if the review praises the food three times. This is the usual way in this kind of study (SemEval). The 22 blind reviews hold 52 labels.

The model's pairs are compared with the test pairs, review by review. A pair in both is a **match**. A pair only the model gave is an **extra**. A pair only the test has is **missed**. From these counts:

- **Precision** = matches / (matches + extras): of what the model said, how much was right.
- **Recall** = matches / (matches + missed): of what was there, how much the model found.
- **F1** = 2 x precision x recall / (precision + recall): one number for both. 1.00 is perfect.

**Three runs.** The model can answer the same review differently each time, even at temperature 0. So each set-up ran three times on the same reviews, and the three F1 scores are averaged. A review with no answer counts as all missed.

**The range (bootstrap).** 22 reviews is a small test. To see how much the score depends on which reviews are in it:

1. Draw 22 reviews from the 22 at random. A review can be drawn twice; some are left out.
2. Score the three runs on this draw and average them.
3. Do this 2,000 times (fixed seed, so it can be repeated).
4. The range is the middle 95% of the 2,000 scores.

The same 2,000 draws are used for every set-up. So the difference between two set-ups also gets a range. If that range includes 0, the test cannot tell the two apart.

### 3.3 Part 2: what the rules were written for

This part needs no test labels, so all 25 test reviews are used. It checks the opinions of run 1: 91 from the baseline, 65 from rules only (one review had no answer), 72 from rules + examples.

| Check | Question | Who checks |
|---|---|---|
| Exact words | Does the opinion have quotes, and is every quote found word for word in the review? | Code |
| Stands alone | Can someone who reads only this opinion tell what is judged and what the customer thinks? | AI judge (sees only the opinion) |
| Adds nothing | Is everything in the opinion said or made clear by the review? | AI judge (sees review and opinion) |
| Keeps the meaning | Does the opinion mean what those words mean in the whole review? | AI judge (sees review and opinion) |

The **AI judge** is a second model that answers each question with yes or no and a one-sentence reason. Two judges were run on all opinions: **Claude Haiku 5.5** and **gpt-oss-120b**. Both come from other companies than the model tested, so neither grades its own kind of answers.

**Checking the judge.** An AI judge can be wrong. The usual check is to compare it with a person on the same items. Code picked 30 opinions (10 from each set-up) and shuffled them. The author answered the same three questions for each, without seeing the set-up or the judges' answers (a **blind** check). The author could also answer "unsure"; such an answer is left out of that question. The judge closer to the author is the one used in the results.

Agreement is the share of items where the judge and the author gave the same answer. **Cohen's kappa** is agreement after removing the agreement expected by luck (0 = luck, 1 = perfect).

## 4. Results

### 4.1 Topic and feeling (22 blind reviews, 3 runs each)

![Average F1 of three runs. The line is the 95% range; the small circles are the single runs.](img/rules-eval-f1.png)

_Average F1 of three runs. The line is the 95% range; the small circles are the single runs._

|  | Baseline | Rules only | Rules + examples |
|---|---|---|---|
| F1, run 1 / 2 / 3 | 0.88 / 0.83 / 0.87 | 0.79 / 0.87 / 0.93 | 0.89 / 0.93 / 0.89 |
| F1, average of 3 | 0.86 (0.79-0.93) | 0.86 (0.79-0.93) | 0.90 (0.85-0.95) |
| Precision, average | 0.79 (0.70-0.88) | 0.84 (0.76-0.91) | 0.88 (0.82-0.95) |
| Recall, average | 0.96 (0.88-1.00) | 0.90 (0.81-0.97) | 0.92 (0.85-0.98) |
| Reviews with no answer (of 75) | 0 | 1 | 0 |

![Each set-up's F1 minus the baseline's, on the same 2,000 draws. Both ranges cross 0.](img/rules-eval-diff.png)

_Each set-up's F1 minus the baseline's, on the same 2,000 draws. Both ranges cross 0._

Rules + examples were higher than the baseline in 88% of the draws; rules only in 54%. All three runs gave exactly the same pairs on only 13-15 of the 25 reviews (baseline 14, rules only 13, rules + examples 15).

### 4.2 Cost and time (average of 3 runs)

![Cost is an estimate for all 225 reviews. Time is for 25 reviews, 4 at a time.](img/rules-eval-cost.png)

_Cost is an estimate for all 225 reviews. Time is for 25 reviews, 4 at a time._

|  | Baseline | Rules only | Rules + examples |
|---|---|---|---|
| Instruction tokens per review | 388 | 1436 | 9851 |
| of which reused from cache | 265 | 872 | 8148 |
| Answer tokens per review | 451 | 4328 | 2133 |
| of which thinking | 336 | 3956 | 1819 |
| Cost for 25 reviews (US$) | 0.0032 | 0.0632 | 0.0393 |
| Cost for 225 reviews, estimate (US$) | 0.03 | 0.58 | 0.35 |
| Time for 25 reviews (seconds) | 61 | 795 | 429 |

The examples make the instruction 7 times longer, but most of it is reused from the provider's cache, and the model thinks much less. So rules + examples are cheaper and faster than rules alone.

### 4.3 What the rules were written for (25 reviews, run 1)

![Share of opinions that pass each check. The black line is the 95% range.](img/rules-eval-quality.png)

_Share of opinions that pass each check. The black line is the 95% range._

|  | Baseline | Rules only | Rules + examples |
|---|---|---|---|
| Opinions | 91 | 65 | 72 |
| Exact words | 0% | 98% (95%-100%) | 100% |
| Stands alone | 63% (52%-76%) | 100% | 99% (96%-100%) |
| Adds nothing | 99% (96%-100%) | 98% (95%-100%) | 99% (95%-100%) |
| Keeps the meaning | 100% | 100% | 100% |

Judge: Claude Haiku 5.5 (see 4.4). Baseline opinions it found do not stand alone include "very bad experience" and "Even cheese had not melted". In rules only, one quote was not word for word (review 43).

### 4.4 Can the judge be trusted? (30 opinions checked by the author)

| Question | Haiku 5.5 vs author | gpt-oss-120b vs author | Haiku vs gpt-oss (228 opinions) |
|---|---|---|---|
| Stands alone | 90% of 29 | 90% of 29 | 93%, kappa 0.76 |
| Adds nothing | 97% of 30 | 90% of 30 | 97%, kappa 0.35 |
| Keeps meaning | 100% of 28 | 100% of 28 | 100%, kappa 0.0 |

The author answered "no" to none of the 30 opinions. "Unsure" answers (left out above): 1 for stands alone, 2 for keeps the meaning. Every disagreement is a judge saying "no" where the author said "yes": the judges are stricter than the author. Both judges failed "It still was okay", where the author was unsure.

Kappa against the author cannot be computed: it needs both sides to say "no" at least once. Haiku agrees with the author a little more on adds nothing (two opinions), so Haiku is used.

Cost of the whole experiment: history notebook 30 $0.12, notebook 04 $0.20, history notebook 32 $0 (free judge), notebook 05 $0.06 (both judges). Total $0.38.

## 5. What the results mean

1. **On topic and feeling, rules + examples score a little higher (0.90 against 0.86), but this is not proven.** The range of the difference includes 0, so 22 test reviews cannot settle it. They do give fewer extra labels (precision 0.88 against 0.79).
2. **Rules without examples do not help.** They score the same as the baseline, cost about 20 times more, think for a long time, and once gave no answer.
3. **One run is not enough.** Rules only scored 0.79 in run 1 and 0.93 in run 3.
4. **The clear gain is in what the rules were written for.** The baseline gives no quotes, so no opinion can be checked against the review; rules + examples quote every opinion. More than 1 in 3 baseline opinions do not make sense alone; with the rules, almost none do. This matters because the opinions will be stored and searched one by one, without the review.
5. **Adds nothing and keeps the meaning do not separate the set-ups.** Keeps the meaning passed every opinion, so as written it cannot tell good from bad.
6. **The judge is not too lenient, but its skill at finding bad opinions is not measured.** On the 30 opinions the author checked, the judges agreed with the author 90-100% of the time, and in every disagreement the judge was the stricter one. But the author found no bad opinion, so the check could not show how well a judge catches one.

## 6. Limits

### 6.1 Will the results hold with more data?

We do not know. This test cannot show it. These are the reasons:

- **One restaurant, one source.** All reviews are about KFC Itis, from Google Maps, from 2021 to 2026. The test reviews come from the same 225 reviews. Reviews of other restaurants, from other sites, or written later can be different, and the scores can change.
- **The rules were shaped on this data.** The author wrote the rules while reading reviews of this restaurant. New kinds of reviews (new complaints, other languages, very long or very short reviews) can need rules that do not exist yet.
- **The topic list is fixed.** The 15 topics were made for these reviews. An opinion about a new topic can be put under a wrong topic or under Unsure.
- **The gap between the set-ups is not proven.** With more test reviews the range gets smaller: about four times more reviews make it about half as wide. Only then can the test show if the 0.04 lead of rules + examples is real. It can also get smaller or disappear.
- **Cost and time are estimates.** The cost for 225 reviews is the cost per review times 225. Longer reviews, or other prices, change the cost.
- **One model, one moment.** Only GLM-5.3-Flash was tested. Another model can gain more or less from the rules. The same model can also change when the provider updates it.

### 6.2 Limits of this test

- **Small test.** 22 blind reviews for part 1, 25 for part 2. The whole data set is 225 reviews.
- **One labeller.** With a second person we could measure how much two people agree; there is none.
- **The model is not fully repeatable.** All three runs agree on only 13-15 of 25 reviews.
- **The judge check is small and one-sided.** One person checked 30 of 228 opinions and found no bad one. So kappa against the person cannot be computed, and the check shows only that the judge is not more lenient than the person. A sample with more weak opinions (for example more from the baseline) would test the judge better.
- **Completeness is not checked.** The three questions look at one opinion at a time. They do not ask whether the model found every opinion in a review. The author raised this while checking. Part 1 checks it only in part: recall counts missed topics, not missed opinions.
- **Part 2 uses one run per set-up**, not three.
- **Review 57** ran out of answer space in run 1 of rules only and counts as all missed.

## 7. Files

| What | Where |
|---|---|
| Run 1 of each set-up | history branch: notebooks/history/30_baseline_ladder.ipynb, data/interim/ladder_v1.json |
| Runs 2 and 3, averages, differences | notebooks/04_compare_baseline.ipynb, data/interim/ladder_runs_v1*.csv/json |
| Exact words, first judge | history branch: notebooks/history/32_opinion_quality.ipynb, data/interim/judge_v1.json, opinion_quality_v1*.csv |
| Two judges, judge check | notebooks/05_judge_opinions.ipynb, data/interim/judge_v2.json, opinion_quality_v2*.csv, judge_vs_author_v1.csv |
| The author's answers and notes | data/labels/judge_human_labels_v1.csv, judge_human_labels_v1_notes.md |
| Test labels | data/labels/test_set_25.csv |
| Scoring code (each pair once per review) | src/kfc_absa/review_counts.py, tests/test_review_counts.py |
