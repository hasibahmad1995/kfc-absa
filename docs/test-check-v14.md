# Test-set check of prompt v14 (notebook 02 output)

Date: 2026-11-29. Data: `data/interim/opinions_v14.csv` vs `data/labels/test_set_25.csv`.
Counting: each review counts once per (master aspect, sentiment) (`kfc_absa.review_counts`). No API calls.
Caveat: the test set is small (22 blind reviews), and the dataset itself is small (225 reviews), so these are rough numbers.

## Scores

Brackets: 95% bootstrap range (2,000 resamples of the reviews; notebooks/03_score_test_set.ipynb).


| Test reviews | Precision | Recall | F1 |
|---|---|---|---|
| 22 blind (aspect + sentiment) | 0.84 (0.77-0.92) | 0.94 (0.84-1.00) | 0.89 (0.81-0.95) |
| 22 blind (aspect only) | 0.86 (0.78-0.93) | 0.96 (0.89-1.00) | 0.91 (0.85-0.95) |
| 3 used to make rules (116, 120, 134) | 1.0 | 1.0 | 1.0 |

Aspect + sentiment on the 22 blind reviews: 49 match, 9 extra (Flash only), 3 missed (test label only), so 12 differences.

* Missed: 145 Food positive; 181 Service negative; 181 Overall positive.
* Extra: 6 Order accuracy negative; 35 Management negative; 57 Menu & portions neutral; 57 Price & value neutral; 66 Overall negative;
  145 Extras positive; 168 Overall positive; 181 Service positive; 220 Overall neutral.

## Rule check of 5 differences picked at random by code

Evidence: `notebooks/03_score_test_set.ipynb`, sections "The differences, side by side" (all 12) and "Five differences picked at
random" (`random.Random(7)` over the 12 rows). Each is judged against [`labelling-rules.md`](labelling-rules.md) and the prompt.

| Review | Difference | Rule | Result |
|---|---|---|---|
| 6 | Flash only: Order accuracy negative (burger with nuggets instead of fillet; 7up missing; garlic mayo missing) | Order accuracy = got what they ordered, complete and correct; dips are part of the order. | Rule supports Flash for the nuggets and the garlic mayo; "No 7up" could mean not offered (test label: Menu & portions). Author to decide. |
| 35 | Flash only: Management negative ("The system at this KFC is chaotic.") | Leave out a part that only sums up points already written. | Test label right: "chaotic" sums up the three problems that follow, so it counts them twice. |
| 57 | Flash only: Menu & portions neutral (could not tell whether "Hot Wings" are spicy) | Leave out a part that only proves a point already written. | Test label right (leaning): it is background to the English menu error, already written as an Ordering system opinion. |
| 145 | Test only: Food positive / Flash only: Extras positive ("Thank you for the ice cream") | Extras = small things given with the food that are not the food itself. | Test label right: ice cream is food. One mistake, counted twice (a miss and an extra). |

Result: of the 5 picked rows, 4 rows (3 mistakes: 35, 57, 145) are Flash's; 1 (review 6) points to the test label, at least in part.

Earlier check (2026-11-29, ad-hoc script, not kept as code): 168, 181, 220, 35 judged as Flash's mistakes and review 6's nuggets
as supporting Flash. Those four Flash mistakes are visible in the side-by-side table of notebook 03.
