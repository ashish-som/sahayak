# AI evaluation report

| | |
|---|---|
| Date | 2026-12-04 |
| Model | gpt-4o-mini |
| Prompt version | v2 |
| Policy version | 2026-12-v1 |
| Evaluation set | eval_applications.csv + eval_labels.csv, 50 applicants, 200 ratings |
| Release gate (>= 85% overall) | PASS (93.0%) |

## Overall
- Accuracy: 93.0% (186 / 200 ratings match the answer key)
- Quotes failing verification: 0
- AI unavailable: 0

## Per criterion

| criterion | accuracy | strong: precision | strong: recall |
|---|---|---|---|
| income shock | 88% | 0.60 | 1.00 |
| medical burden | 94% | 0.92 | 0.86 |
| caregiving load | 92% | 0.82 | 1.00 |
| housing insecurity | 98% | 0.91 | 1.00 |

## Confusion matrix, all criteria (rows = answer key, columns = AI)

| answer key \ AI | none | moderate | strong |
|---|---|---|---|
| none | 104 | 2 | 1 |
| moderate | 0 | 42 | 9 |
| strong | 1 | 1 | 40 |

## Largest errors: none <-> strong, 5 points each (2)

| app_id | criterion | answer key | ai | quote |
|---|---|---|---|---|
| EVAL-0034 | income_shock | none | strong | We are staying with relatives since we could not pay rent. |
| EVAL-0041 | medical_burden | strong | none |  |

## Notes
- Labels come from synthetic templates; real statements will be harder, so treat this as an upper bound.
- Small set: about 10 'strong' cases per criterion, so precision and recall on 'strong' are rough. A production evaluation set should be larger and officer-rated.
