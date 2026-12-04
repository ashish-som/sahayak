# AI evaluation report

| | |
|---|---|
| Date | 2026-12-04 |
| Model | gpt-4o-mini |
| Prompt version | v3 |
| Policy version | 2026-12-v1 |
| Evaluation set | eval_applications.csv + eval_labels.csv, 50 applicants, 200 ratings |
| Release gate (>= 85% overall) | PASS (97.0%) |

## Overall
- Accuracy: 97.0% (194 / 200 ratings match the answer key)
- Quotes failing verification: 0
- AI unavailable: 0

## Per criterion

| criterion | accuracy | strong: precision | strong: recall |
|---|---|---|---|
| income shock | 96% | 0.82 | 1.00 |
| medical burden | 98% | 1.00 | 0.93 |
| caregiving load | 94% | 1.00 | 1.00 |
| housing insecurity | 100% | 1.00 | 1.00 |

## Confusion matrix, all criteria (rows = answer key, columns = AI)

| answer key \ AI | none | moderate | strong |
|---|---|---|---|
| none | 103 | 3 | 1 |
| moderate | 0 | 50 | 1 |
| strong | 0 | 1 | 41 |

## Largest errors: none <-> strong, 5 points each (1)

| app_id | criterion | answer key | ai | quote |
|---|---|---|---|---|
| EVAL-0034 | income_shock | none | strong | could not pay rent |

## Notes
- Labels come from synthetic templates; real statements will be harder, so treat this as an upper bound.
- Small set: about 10 'strong' cases per criterion, so precision and recall on 'strong' are rough. A production evaluation set should be larger and officer-rated.
