# Experiment runner

This directory contains the reproducible evaluation infrastructure for the
journal extension. It never invents dataset files or model outputs.

The backend is now a single SQLite application (`backend/main.py`); the old
Qdrant/conference API is not required. The runner is included in the refactored
project, but **real data/model experiments are intentionally left for you to
run**. Mock smoke-test outputs are labelled and are not empirical evidence.

## Quick start

From `backend/`:

```bash
python -m research.experiments.runner --mode prepare
python -m research.experiments.runner --mode offline-promotion
python -m research.experiments.runner --mode offline-robustness
python -m research.experiments.runner --mode mock-smoke
python -m research.experiments.runner --mode e1-e2 --profile local_small
```

Default outputs are under `experiments/outputs/`. The checked summary of
executed/blocked experiments is in [RESULTS.md](RESULTS.md).

## Modes

### `prepare`

Loads every configured benchmark, pairs dirty/clean rows and columns, builds a
grouped leakage-controlled split, constructs training-only DKB/CL/policy pools,
and certifies rules on the development split. Missing datasets are recorded as
blocked.

### `offline-promotion` (E3, no model)

Runs deterministic variants:

- `dkb_only`
- `dkb_plus_cl_cases`
- `naive_promotion`
- `validated_promotion`
- `validated_fast_path`

It exports per-cell JSONL/CSV, metrics JSON, split manifests, knowledge files,
candidate files and budget-local SQLite audit stores. Metrics include accuracy,
precision/recall/F1, review rate, active rule count, preservation audits and
seen-pattern/unseen-value subsets.

### `offline-robustness` (E4, no model)

Runs deterministic variants for DKB dropout, conflicting rules, a labelled
context-scope probe, and 10%/20% synthetic wrong-CL labels. Synthetic
interventions are explicitly recorded in the output metadata.

### `mock-smoke`

Runs E1/E2 with a mock adapter on a small cell budget. Every report and
prediction is labelled `mock: true`. These metrics are software checks, never
empirical results.

### `e1-e2` (requires a permitted model)

Runs E1 knowledge-source configurations and E2 orchestration comparisons. A
paid commercial profile is refused unless `--allow-paid-apis` is explicitly
passed. If no local endpoint is configured, the runner writes a blocked report
and makes no model calls.

## Configuration

The defaults cover Beers, Hospital, Tax, Rayyan and AddressTable paths. The
repository includes an AddressTable US slice; Rayyan and the AddressTable
DE/CH/AT diagnostic are reported unavailable when their files are absent. A JSON
config can be passed with `--config`:

```json
{
  "name": "journal-e1-e2",
  "datasets": [
    {
      "name": "hospital",
      "dirty_path": "/path/to/testdata/hospital/dirty.csv",
      "clean_path": "/path/to/testdata/hospital/clean.csv",
      "entity_column": "provider_number",
      "context_columns": ["name", "city", "state", "zip"]
    }
  ],
  "methods_e1": ["llm_only", "policy_only", "dkb_only", "cl_only", "both_direct", "conference"],
  "methods_e2": ["sequential", "conference", "evidence_parallel", "role_aware", "parallel_generic_check", "both_direct"],
  "top_k_rules": 5,
  "top_k_cases": 5,
  "max_test_cells": 200,
  "cl_per_column": 20,
  "e3_budgets": [20, 40],
  "seed": 42,
  "allow_paid_apis": false
}
```

`max_test_cells` is useful for budgeted runs; for the journal protocol use all
eligible cells.

## Leakage controls

- Split groups are formed by entity (when available) or dirty value; the runner
  builds both strategies and selects the one with more usable dev/test cells.
- Dev/test cells whose dirty value appears in an earlier split are `excluded`.
  For dirty-value groups, row/entity overlap with train/dev is also excluded.
- The DKB/CL/policy builder uses training rows only; CL seed entries are
  labelled `oracle_simulation`.
- Rule certification uses the development split only.
- `assert_no_reference_leakage` fails the pipeline if a test cell or test dirty
  value appears in the training CL or training rows.

Excluded cells remain in the manifest for audit.

## Outputs

```
experiments/outputs/
  real_offline/
    dataset_preparation_report.json
    offline_promotion_summary.json
    offline_robustness_summary.json
    datasets/<name>/split_manifest.json
    datasets/<name>/knowledge/rules.jsonl
    datasets/<name>/knowledge/cases.jsonl
    <name>/budget_<n>/{candidates_*.jsonl,store_*.db,<variant>/predictions.*,metrics.json}
    <name>/offline_promotion_report.json
    <name>/offline_robustness_report.json
  mock/
    mock_smoke/mock_smoke_report.json ...
  blocked_e1_e2/
    e1_e2_report.json
```

`experiments/outputs/` is generated locally and ignored by git.

## External baselines

`baselines.discover_external_baselines()` checks whether the official Baran
implementation/command is actually available. If it is not, the status records
the missing dependency. No score is fabricated or substituted.
