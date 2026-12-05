# Notes on the author's labels for the judge check

Sheet: `judge_human_labels_v1.csv` (30 opinions, made by `notebooks/05_judge_opinions.ipynb`). The key that links each item to its
set-up is kept apart in `data/interim/judge_human_key_v1.csv`, so the author does not see which set-up wrote an opinion, or what
the judges said.

## How the labels were collected

- Date: 2026-11-30 to 2026-12-01. The author labelled in chat, away from a PC. Claude wrote the answers into the sheet.
- The author saw, for each item: the stars, the review and the opinion. For question A (stands alone) only the opinion was shown.

## A change in the instructions (round 1 -> round 2)

**Round 1** (items 1-5, all three questions at once). The instructions did not say that each opinion is **one of several** opinions
from the same review. The author therefore judged items 3, 4 and 5 as "no, no, no" because other parts of the review were missing
from the opinion. Those parts were in other opinions of the same review. Round 1 answers for items 1, 3, 4 and 5 are **not used**.
Item 2 kept its round 1 answer (yes, yes, yes): the change does not affect it (the review has one opinion).

Round 1 answers, kept here for the record:

| Item | A | B | C | Author's note |
|---|---|---|---|---|
| 1 | (unclear) | (unclear) | (unclear) | Clear that it is about customer service, but not what happened or why. |
| 2 | yes | yes | yes | |
| 3 | no | no | no | Chicken taste and fries left out; only the last part of the review. Felt like the review was not fully decomposed. |
| 4 | no | no | no | Raw chicken, small nuggets, order rejected but money taken: missing. |
| 5 | no | no | no | Customer service and staff attitude left out. |

**Round 2** (from item 1 on, one question at a time). The instructions now say:

- Each row is one opinion out of several from the same review. The questions are about this one opinion only.
- **A. Stands alone:** reading only this opinion, can you understand what it is about and what the customer thinks?
- **B. Adds nothing:** does the opinion say anything the review does not say? It does not need to say everything.
- **C. Keeps the meaning:** do the opinion's own words still mean what the customer meant by them (not twisted, for example sarcasm
  read as praise)? It does not need to express the whole review.

## Round 2 answers (all 30 items)

The answers and the author's remarks are in the sheet (`note` column). The author could answer "unsure" when neither yes nor no fit.

| Question | Yes | Unsure | No |
|---|---|---|---|
| A. Stands alone | 29 | 1 (item 23) | 0 |
| B. Adds nothing | 30 | 0 | 0 |
| C. Keeps the meaning | 28 | 2 (items 12, 23) | 0 |

Remarks that matter for the report:

- **Item 23** ("It still was okay"): A and C unsure. Read alone, it does not say what was okay; it copies the review's words without
  their context. Both judges failed it on "stands alone".
- **Item 12** (receipts do not print): C unsure. The customer was very angry overall; this opinion alone does not show that anger.
- **Item 17** is the same review and almost the same opinion as item 12, from another set-up. There the author answered C = yes.
- **Item 16**: "this KFC" does not say which KFC when read alone. In this project every review is about KFC Itis, so it is clear here.
- **Items 15, 16, 20, 21**: the author noted that one opinion is not the whole story. This is the completeness point below.
- **Item 22**: the author noted that when A and B are yes, C was also yes. Over all 30 items, C never caught anything B missed.
- **Item 28**: the author answered A, B and C in one message (the review was already known from item 25). **Item 30**: same review and
  same opinion in other words as item 28, so the author gave the same answers.

Result (notebook 06, `data/interim/judge_vs_author_v1.csv`): the judges agree with the author on 90-100% of items, and every
disagreement is a judge saying "no" where the author said "yes". Kappa cannot be computed, because the author never answered "no".

## What the author's round 1 remarks show

The author's round 1 view is a real check that the three questions do not cover: **completeness**, i.e. did the model take every
opinion from the review. It is checked only in part, by topic, in part 1 of the evaluation (recall). While looking at item 3's other
opinions, Claude noted that "don't go for the food" and "go for the drinks" became two opinions, which may be one split too many.
