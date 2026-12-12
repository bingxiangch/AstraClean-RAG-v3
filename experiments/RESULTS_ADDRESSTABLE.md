# AddressTable E2: corrected strategy comparison

Real local run: 100 aligned AddressTable US records, 25 leakage-controlled test cells, local `qwen2.5:3b-instruct` via Ollama. No paid API. The runner builds DKB/CL from the training split; all methods share the same split, pool, model and input.

## Definitions after correction

- **Conference historical**: one repair call with `value/guidance/context` and retrieved DKB/CL evidence, then a mediation call when both sources are retrieved. It records conflict metadata but preserves the historical suggest behavior. This is a reconstruction, not the new role-aware or evidence-level method.
- **Evidence Parallel (new control)**: one repair prompt containing both DKB and CL evidence even when no executable candidate exists; a model-reported conflict summary routes to review. It is explicitly a new control, not the conference baseline.
- **Role-aware**: proposal plus independent verification; `suggest` requires no violations, either demonstrated rule support or demonstrated case support, scope not failed, and no unresolved numeric/conflict semantic risk.

## Overall metrics

| Strategy | n | Accuracy | Precision | Recall | F1 | Review rate | Calls | Risk@70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sequential | 25 | 0.1600 | 0.1600 | 0.1600 | 0.1600 | 0.1200 | 25 | 0.8333 |
| Conference historical | 25 | 0.0400 | 0.0400 | 0.0400 | 0.0400 | 0.0000 | 50 | 0.9444 |
| Evidence Parallel (new) | 25 | 0.1200 | 0.1250 | 0.1200 | 0.1224 | 0.0400 | 25 | 0.8889 |
| Role-aware | 25 | 0.1600 | 0.1600 | 0.1600 | 0.1600 | 1.0000 | 28 | 0.8333 |
| Parallel + generic check | 25 | 0.0400 | 0.0400 | 0.0400 | 0.0400 | 1.0000 | 75 | 0.9444 |
| Matched direct | 25 | 0.1600 | 0.1600 | 0.1600 | 0.1600 | 0.0000 | 25 | 0.8333 |

## F1 by column

| Strategy | road (n=11) | region (n=6) | postcode (n=2) |
|---|---:|---:|---:|
| Sequential | 0.0909 | 0.5000 | 0.0000 |
| Conference historical | 0.0909 | 0.0000 | 0.0000 |
| Evidence Parallel (new) | 0.0909 | 0.3333 | 0.0000 |
| Role-aware | 0.0909 | 0.5000 | 0.0000 |
| Parallel + generic check | 0.0909 | 0.0000 | 0.0000 |
| Matched direct | 0.0909 | 0.5000 | 0.0000 |

## Paired comparison

- Role-aware − Conference accuracy: 0.12 (95% cluster bootstrap -0.037037037037037035 to 0.28; groups=15).
- McNemar role-aware only correct 4, conference only correct 1, p=0.375.

## What the correction changed

- Conference `llm_calls` is now 50 for 25 cells (two calls per cell), not 0. The historical baseline is no longer gated on executable candidates.
- Evidence Parallel makes 25 calls and uses retrieved textual/non-adaptable evidence; it is a separate control.
- Rule support and case support are independent in `VerificationProfile` and in decision traces.
- Role-aware routing no longer requires `case_support == demonstrated`; rule-only and case-only unit tests now produce `suggest` with `verified_rule_support` / `verified_case_support`.
- Numeric/unit values with unknown semantic preservation now carry `semantic_risk = numeric_unverified` and are reviewed rather than treated as a pass.
- Every LLM call in traces/predictions records `prompt_text`, and predictions record retrieved rule/case IDs, support, semantic risk and routing reason.

## Remaining empirical finding

- In this AddressTable split, role-aware still routed **all 25 cells** to review. This is not the old case-only rule: rule-only/case-only tests pass. The runner-built DKB/CL contain no deterministic candidate matching the 3B model output for these cells (all support fields are absent), so review is the correct conservative outcome. This is a knowledge-construction/coverage issue, not a routing-condition issue.
- Sequential, role-aware and matched direct have the same primary F1 (0.16); the matched direct and sequential auto-suggest most values, while role-aware defers. F1 is not a reliability measure here.
- Conference historical F1 is 0.04 and Evidence Parallel 0.122; the differences are not statistically distinguishable on 25 cells (McNemar p=0.375, bootstrap CI includes 0).
- The test set is small and the model is 3B. These numbers validate the corrected implementation and expose trade-offs; they are not paper-level claims. No thresholds were tuned on this test split.


## Development-split sanity check

This run was used only to check that the corrected implementation executes on a non-test split. No threshold or rule was changed from it.

| Strategy | dev n | Accuracy | F1 | Review rate | Calls |
|---|---:|---:|---:|---:|---:|
| Sequential | 23 | 0.0000 | 0.0000 | 0.0870 | 23 |
| Conference historical | 23 | 0.1304 | 0.1304 | 0.0000 | 46 |
| Evidence Parallel (new) | 23 | 0.2174 | 0.2174 | 0.0000 | 23 |
| Role-aware | 23 | 0.0435 | 0.0435 | 1.0000 | 25 |

Role-aware again deferred all dev cells because no deterministic rule/case candidate matched the model output; this is the same support-coverage issue observed on test, not a case-only routing gate. The final test run above was not used to tune thresholds.
