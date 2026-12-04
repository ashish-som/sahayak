> **Historical report, made before the evaluation set was separated.** These 200 ratings came from the production run on the synthetic intake, scored against that intake's generator key. Later reports use the separate labelled set in `data/eval/`.

# AI evaluation report

| | |
|---|---|
| Date | 2026-12-04 |
| Model | gpt-4o-mini |
| Prompt version | v1 |
| Policy version | 2026-12-v1 |
| Evaluation set | production results (synthetic intake) + its generator key, 200 applicants, 800 ratings |
| Release gate (>= 85% overall) | PASS (91.4%) |

## Overall
- Accuracy: 91.4% (731 / 800 ratings match the answer key)
- Quotes failing verification: 1
- AI unavailable: 0

## Per criterion

| criterion | accuracy | strong: precision | strong: recall |
|---|---|---|---|
| income shock | 89% | 0.62 | 1.00 |
| medical burden | 92% | 0.79 | 0.98 |
| caregiving load | 90% | 0.75 | 1.00 |
| housing insecurity | 94% | 0.81 | 1.00 |

## Confusion matrix, all criteria (rows = answer key, columns = AI)

| answer key \ AI | none | moderate | strong |
|---|---|---|---|
| none | 380 | 4 | 8 |
| moderate | 2 | 171 | 54 |
| strong | 0 | 1 | 180 |

## Largest errors: none <-> strong, 5 points each (8)

| app_id | criterion | answer key | ai | quote |
|---|---|---|---|---|
| APP-0041 | income_shock | none | strong | We are staying with relatives since we could not pay rent. |
| APP-0062 | medical_burden | none | strong | "My son has cerebral palsy and needs someone with him at all times." |
| APP-0114 | income_shock | none | strong | We are staying with relatives since we could not pay rent. |
| APP-0120 | income_shock | none | strong | the treatment takes most of what we earn |
| APP-0145 | income_shock | none | strong | We are four months behind on rent and the owner wants us out. |
| APP-0160 | income_shock | none | strong | We are staying with relatives since we could not pay rent. |
| APP-0183 | income_shock | none | strong | We are staying with relatives since we could not pay rent. |
| APP-0203 | income_shock | none | strong | We are four months behind on rent and the owner wants us out. |

## Notes
- Labels come from synthetic templates; real statements will be harder, so treat this as an upper bound.
- A report on mock results only tests this evaluation code: the mock is built from these labels.
