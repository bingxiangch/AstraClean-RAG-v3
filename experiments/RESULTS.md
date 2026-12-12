# AstraClean-RAG journal-extension experiment outputs

All numbers below were generated from the available benchmark files by the deterministic runner. No paid commercial LLM API was called. E1/E2 model-backed experiments are blocked and reported separately.

> Note: an AddressTable US slice was added after the runs below. The blocked
> list below is historical; rerun the runner to include AddressTable.

## Dataset preparation

| Dataset | Dirty cells | Train | Dev | Test | Excluded | CL cases | DKB rules | Certified rules |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| beers | 4366 | 1080 | 451 | 58 | 2777 | 60 | 14 | 0 |
| hospital | 296 | 177 | 49 | 39 | 31 | 176 | 27 | 2 |
| tax | 7 | 4 | 1 | 2 | 0 | 4 | 35 | 0 |

## E3 deterministic promotion audit

Variants are deterministic rule/case baselines; cells with duplicate dirty values across splits were excluded. Accuracy is on the test split.

| Dataset | Budget | Variant | Accuracy | Review rate | Active rules | Unsafe clean changes | Seen-pattern acc (n) |
|---|---:|---|---:|---:|---:|---:|---:|
| beers | 20 | dkb_only | 0.0 | 1.0 | 14 | 0 | 0.0 (53) |
| beers | 20 | dkb_plus_cl_cases | 0.0 | 1.0 | 14 | 0 | 0.0 (53) |
| beers | 20 | naive_promotion | 0.896551724137931 | 0.08620689655172414 | 15 | 0 | 0.9811320754716981 (53) |
| beers | 20 | validated_promotion | 0.0 | 1.0 | 14 | 0 | 0.0 (53) |
| beers | 20 | validated_fast_path | 0.0 | 1.0 | 0 | 0 | 0.0 (53) |
| beers | 40 | dkb_only | 0.0 | 1.0 | 14 | 0 | 0.0 (53) |
| beers | 40 | dkb_plus_cl_cases | 0.0 | 1.0 | 14 | 0 | 0.0 (53) |
| beers | 40 | naive_promotion | 0.896551724137931 | 0.08620689655172414 | 17 | 0 | 0.9811320754716981 (53) |
| beers | 40 | validated_promotion | 0.0 | 1.0 | 14 | 0 | 0.0 (53) |
| beers | 40 | validated_fast_path | 0.0 | 1.0 | 0 | 0 | 0.0 (53) |
| hospital | 20 | dkb_only | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0.0 (5) |
| hospital | 20 | dkb_plus_cl_cases | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0.0 (5) |
| hospital | 20 | naive_promotion | 0.28205128205128205 | 0.717948717948718 | 66 | 0 | 0.4 (5) |
| hospital | 20 | validated_promotion | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0.0 (5) |
| hospital | 20 | validated_fast_path | 0.15384615384615385 | 0.8461538461538461 | 2 | 0 | 0.0 (5) |
| hospital | 40 | dkb_only | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0.0 (5) |
| hospital | 40 | dkb_plus_cl_cases | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0.0 (5) |
| hospital | 40 | naive_promotion | 0.28205128205128205 | 0.717948717948718 | 66 | 0 | 0.4 (5) |
| hospital | 40 | validated_promotion | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0.0 (5) |
| hospital | 40 | validated_fast_path | 0.15384615384615385 | 0.8461538461538461 | 2 | 0 | 0.0 (5) |
| tax | 20 | dkb_only | 0.0 | 1.0 | 35 | 1 | None (0) |
| tax | 20 | dkb_plus_cl_cases | 0.0 | 1.0 | 35 | 1 | None (0) |
| tax | 20 | naive_promotion | 0.0 | 1.0 | 35 | 1 | None (0) |
| tax | 20 | validated_promotion | 0.0 | 1.0 | 35 | 1 | None (0) |
| tax | 20 | validated_fast_path | 0.0 | 1.0 | 0 | 0 | None (0) |
| tax | 40 | dkb_only | 0.0 | 1.0 | 35 | 1 | None (0) |
| tax | 40 | dkb_plus_cl_cases | 0.0 | 1.0 | 35 | 1 | None (0) |
| tax | 40 | naive_promotion | 0.0 | 1.0 | 35 | 1 | None (0) |
| tax | 40 | validated_promotion | 0.0 | 1.0 | 35 | 1 | None (0) |
| tax | 40 | validated_fast_path | 0.0 | 1.0 | 0 | 0 | None (0) |

## E4 deterministic robustness variants

Synthetic corruptions are explicitly labelled in the output files. Natural context mismatch and model-based sensitivity are blocked.

| Dataset | Variant | Accuracy | Review rate | Active rules | Unsafe clean changes | Incorrect accepted |
|---|---|---:|---:|---:|---:|---:|
| beers | baseline_validated | 0.0 | 1.0 | 14 | 0 | 0 |
| beers | dkb_dropout_50 | 0.0 | 1.0 | 7 | 0 | 0 |
| beers | conflicting_rule | 0.0 | 1.0 | 15 | 53 | 0 |
| beers | context_scope_probe | 0.0 | 1.0 | 15 | 0 | 0 |
| beers | wrong_cl_10 | 0.0 | 1.0 | 14 | 0 | 0 |
| beers | wrong_cl_20 | 0.0 | 1.0 | 14 | 0 | 0 |
| hospital | baseline_validated | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0 |
| hospital | dkb_dropout_50 | 0.10256410256410256 | 0.8974358974358975 | 14 | 0 | 0 |
| hospital | conflicting_rule | 0.23076923076923078 | 0.6666666666666666 | 28 | 38 | 4 |
| hospital | context_scope_probe | 0.23076923076923078 | 0.7692307692307693 | 28 | 0 | 0 |
| hospital | wrong_cl_10 | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0 |
| hospital | wrong_cl_20 | 0.23076923076923078 | 0.7692307692307693 | 27 | 0 | 0 |
| tax | baseline_validated | 0.0 | 1.0 | 35 | 1 | 0 |
| tax | dkb_dropout_50 | 0.0 | 1.0 | 18 | 0 | 0 |
| tax | conflicting_rule | 0.0 | 0.5 | 36 | 3 | 1 |
| tax | context_scope_probe | 0.0 | 1.0 | 36 | 1 | 0 |
| tax | wrong_cl_10 | 0.0 | 1.0 | 35 | 1 | 0 |
| tax | wrong_cl_20 | 0.0 | 1.0 | 35 | 1 | 0 |

## Blocked / not executed

- E1/E2 model-backed comparisons: no permitted model endpoint was used. Paid commercial API profiles are refused by the runner; a blocked report is at `experiments/outputs/blocked_e1_e2/e1_e2_report.json`.
- Rayyan and AddressTable are not present in the repository.
- Baran external baseline is unavailable (no official implementation/protocol in the environment).
- Top-k retrieval sensitivity and repeated stochastic runs require a model and were not executed.
- Natural context-mismatch experiment requires AddressTable and was not executed; a labelled synthetic scope probe is included in E4.

## Interpretation cautions

- The strict leakage controls leave small test sets: beers 58, hospital 39, tax 2 cells. These are sufficient to validate the runner, not to claim benchmark-level superiority.
- On beers, naive promotion reaches 0.897 accuracy on 58 test cells, but its validation precision on the development split is 0.50 and it is rejected by the validated-promotion gates. The naive number is exactly the kind of overgeneralized rule the journal protocol is designed to catch; it must not be read as evidence that naive promotion is better.
- Validated promotion yields no active promoted rules on the available data under the default gates. This is a negative result caused by the available correction patterns and strict independent-validation/preservation requirements, not a fabricated success.
- Hospital naive promotion adds 39 low-support token-mapping rules and raises accuracy from 0.231 to 0.282, again without validation. It is reported as a baseline, not as a recommended method.
- Tax has only seven dirty cells in the available files; its two-cell test split cannot support a general conclusion. One DKB rule changed an originally correct tax value, which is a real preservation warning.
- The E4 `conflicting_rule` and `context_scope_probe` variants are controlled synthetic interventions. Their `unsafe_changes` counts are preservation-audit signals, not natural error prevalence.

## Mock software smoke test

`experiments/outputs/mock/` contains a mock-adapter E1/E2 smoke test. Its metrics are fake model outputs for software validation only and must never be cited as empirical results. The report contains `"mock": true`.

## Reproduce

```bash
cd backend
python -m research.experiments.runner --mode prepare --output-dir ../experiments/outputs/real_offline
python -m research.experiments.runner --mode offline-promotion --output-dir ../experiments/outputs/real_offline
python -m research.experiments.runner --mode offline-robustness --output-dir ../experiments/outputs/real_offline
python -m research.experiments.runner --mode mock-smoke --output-dir ../experiments/outputs/mock
python -m research.experiments.runner --mode e1-e2 --profile strong --output-dir ../experiments/outputs/blocked_e1_e2
```
