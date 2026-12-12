"""Configuration-driven experiment runner.

The runner can prepare datasets, run E1/E2 with an explicitly configured model,
and run deterministic E3/E4 audits that need no model at all.  Paid commercial
models are refused unless ``allow_paid_apis`` is explicitly set; the default
offline runs never call an external model.

Mock runs are written under an explicitly ``mock`` output directory and every
prediction/report carries ``mock: true``.  Mock metrics are software checks,
never empirical evidence.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import Field

from ..evolution import PromotionError, approve_candidate, discover_candidates
from ..knowledge import (
    KnowledgeBase,
    KnowledgeRetriever,
    load_rows,
    rule_from_row,
)
from ..llm import (
    LLMAdapter,
    LLMConfigurationError,
    MockLLMAdapter,
    resolve_adapter_from_env,
)
from ..logging_config import configure_research_logging
from ..models import Case, PromotionThresholds, ResearchModel, Rule, TransformSpec, utc_now
from ..rule_engine import (
    apply_transformation,
    execute_rules,
    infer_transformations,
    normalise_column,
    rule_applies,
    rule_is_certified,
)
from ..store import ResearchStore
from .baselines import discover_external_baselines
from .datasets import (
    BenchmarkCell,
    BenchmarkDataset,
    DatasetSpec,
    DatasetUnavailable,
    default_dataset_specs,
    load_benchmark_dataset,
)
from .knowledge_builder import (
    KnowledgePools,
    build_knowledge_pools,
    certify_rules_on_dev,
)
from .metrics import (
    Prediction,
    cluster_bootstrap_ci,
    compute_metrics,
    dual_source_gain,
    mcnemar_test,
    plot_risk_coverage,
    risk_coverage_curve,
    write_metrics_json,
    write_predictions_csv,
    write_predictions_jsonl,
)
from .methods import (
    CaseAdaptationOnlyMethod,
    DirectKnowledgeMethod,
    HybridDeterministicMethod,
    ParallelGenericVerificationMethod,
    RulesOnlyMethod,
    StrategyMethod,
)
from .splits import (
    SplitManifest,
    build_split_manifest,
    cells_for_split,
    row_indices_for_split,
    save_manifest,
)

E1_METHODS = [
    "llm_only",
    "policy_only",
    "prepared_dkb_only",
    "acquired_dkb_only",
    "cl_only",
    "full",
    "both_direct",
    "conference",
]
E2_METHODS = [
    "mediation",
    "sequential",
    "conference",
    "evidence_parallel",
    "role_aware",
    "parallel_generic_check",
    "both_direct",
]
DEFAULT_THRESHOLDS = PromotionThresholds()


class ExperimentConfig(ResearchModel):
    name: str = "astraclean-journal-experiment"
    output_dir: str = "experiments/outputs"
    datasets: List[DatasetSpec] = Field(default_factory=list)
    methods_e1: List[str] = Field(default_factory=lambda: list(E1_METHODS))
    methods_e2: List[str] = Field(default_factory=lambda: list(E2_METHODS))
    top_k_rules: int = 3
    top_k_cases: int = 3
    max_test_cells: Optional[int] = None
    cl_per_column: int = 10
    e3_budgets: List[int] = Field(default_factory=lambda: [20, 40])
    seed: int = 42
    allow_paid_apis: bool = False
    mock: bool = False
    preset: str = ""


@dataclass
class DatasetBundle:
    dataset: BenchmarkDataset
    manifest: SplitManifest
    pools: KnowledgePools
    test_cells: List[BenchmarkCell]
    dev_cells: List[BenchmarkCell]
    group_by_cell: Dict[str, str]
    dataset_dir: Path


class LeakageError(RuntimeError):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_config(base_dir: Optional[Path] = None) -> ExperimentConfig:
    base = Path(base_dir or repo_root())
    return ExperimentConfig(
        datasets=list(default_dataset_specs(base).values()),
        output_dir=str(base / "experiments" / "outputs"),
    )


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return path


def _write_models_jsonl(path: Path, models: Iterable[ResearchModel]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for model in models:
            handle.write(
                json.dumps(model.model_dump(mode="json"), ensure_ascii=False)
                + "\n"
            )
    return path


def _write_knowledge_snapshot(
    pools: KnowledgePools,
    dataset_dir: Path,
) -> str:
    """Freeze the effective knowledge contents and return a stable snapshot id."""

    payload = {
        "rule_ids": sorted(rule.rule_id for rule in pools.rules),
        "case_ids": sorted(case.case_id for case in pools.cases),
        "acquired_rule_ids": sorted(
            rule.rule_id for rule in pools.acquired_rules
        ),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    payload["snapshot_id"] = digest
    _write_json(dataset_dir / "knowledge" / "snapshot.json", payload)
    return digest


def _clean_value_entries(
    dataset: BenchmarkDataset,
    manifest: SplitManifest,
    split: str,
    *,
    per_column: int = 200,
) -> List[Dict[str, Any]]:
    rows = sorted(row_indices_for_split(manifest, split))
    entries: List[Dict[str, Any]] = []
    for column in dataset.paired_columns:
        values = dataset.clean_values_by_column.get(column, [])
        count = 0
        for row_index in rows:
            if row_index >= len(values):
                continue
            entries.append(
                {
                    "value": values[row_index],
                    "column": column,
                    "dataset": dataset.name,
                    "context": {},
                }
            )
            count += 1
            if count >= per_column:
                break
    return entries


def prepare_bundle(
    spec: DatasetSpec,
    *,
    output_dir: Path,
    cl_per_column: int = 20,
    max_test_cells: Optional[int] = None,
    split_seed: str = "split-v1",
) -> DatasetBundle:
    dataset = load_benchmark_dataset(spec, base_dir=repo_root())
    manifest = build_split_manifest(dataset, seed=split_seed)
    dataset_dir = output_dir / "datasets" / dataset.name
    save_manifest(manifest, dataset_dir / "split_manifest.json")

    pools = build_knowledge_pools(
        dataset, manifest, cl_per_column=cl_per_column
    )
    certified_rules, certification_diagnostics = certify_rules_on_dev(
        pools.rules, dataset, manifest
    )
    pools.rules = certified_rules
    pools.diagnostics["certification"] = certification_diagnostics
    acquired_path = dataset_dir / "knowledge" / "acquired_rules.jsonl"
    if acquired_path.exists():
        acquired_rules = [rule_from_row(row) for row in load_rows(acquired_path)]
        pools.acquired_rules = acquired_rules
        pools.diagnostics["acquired_rules"] = len(acquired_rules)
    _write_models_jsonl(dataset_dir / "knowledge" / "rules.jsonl", pools.rules)
    _write_models_jsonl(
        dataset_dir / "knowledge" / "acquired_rules.jsonl",
        pools.acquired_rules,
    )
    _write_models_jsonl(dataset_dir / "knowledge" / "cases.jsonl", pools.cases)
    snapshot_id = _write_knowledge_snapshot(pools, dataset_dir)
    pools.diagnostics["snapshot_id"] = snapshot_id
    _write_json(
        dataset_dir / "knowledge" / "diagnostics.json",
        pools.diagnostics,
    )
    _write_json(
        dataset_dir / "dataset_profile.json",
        {
            "name": dataset.name,
            "dirty_path": dataset.dirty_path,
            "clean_path": dataset.clean_path,
            "source_hashes": dataset.source_hashes,
            "row_count": dataset.row_count,
            "dirty_columns": dataset.dirty_columns,
            "clean_columns": dataset.clean_columns,
            "paired_columns": dataset.paired_columns,
            "dirty_cells": len(dataset.cells),
            "warnings": dataset.warnings,
        },
    )

    cell_lookup = {cell.cell_id: cell for cell in dataset.cells}
    test_cells = [
        cell_lookup[item.cell_id]
        for item in cells_for_split(manifest, "test")
        if item.cell_id in cell_lookup
    ]
    dev_cells = [
        cell_lookup[item.cell_id]
        for item in cells_for_split(manifest, "dev")
        if item.cell_id in cell_lookup
    ]
    test_cells.sort(key=lambda cell: cell.cell_id)
    if max_test_cells is not None:
        test_cells = test_cells[: max(1, max_test_cells)]
    group_by_cell = {item.cell_id: item.group_id for item in manifest.cells}

    bundle = DatasetBundle(
        dataset=dataset,
        manifest=manifest,
        pools=pools,
        test_cells=test_cells,
        dev_cells=dev_cells,
        group_by_cell=group_by_cell,
        dataset_dir=dataset_dir,
    )
    assert_no_reference_leakage(bundle)
    return bundle


def assert_no_reference_leakage(bundle: DatasetBundle) -> None:
    test_cells = {cell.cell_id for cell in bundle.test_cells}
    test_rows = {cell.row_index for cell in bundle.test_cells}
    train_rows = set(bundle.pools.train_row_indices)
    if test_rows & train_rows:
        raise LeakageError("test rows overlap with training rows")
    train_case_cell_ids = {
        case.metadata.get("cell_id")
        for case in bundle.pools.cases
        if case.metadata.get("cell_id")
    }
    if test_cells & train_case_cell_ids:
        raise LeakageError("test cells were used to seed the correction log")
    train_cl_keys = {
        (
            normalise_column(case.column),
            str(case.dirty_value).strip().casefold(),
        )
        for case in bundle.pools.cases
    }
    test_keys = {
        (normalise_column(cell.column), str(cell.dirty_value).strip().casefold())
        for cell in bundle.test_cells
    }
    if train_cl_keys & test_keys:
        raise LeakageError("a test dirty value appears in the training CL")


def scripted_mock(prompt: str):
    if "State whether they support" in prompt:
        return {
            "mode": "aligned",
            "repair": "MOCK",
            "evidence": [],
            "justification": "mock mediation",
        }
    if "data cleaning mediator" in prompt:
        return {
            "mode": "aligned",
            "decision": "MOCK",
            "reasoning": "mock mediation",
            "confidence": 0.5,
        }
    if "Proposed repair" in prompt and "decision" in prompt:
        return {"decision": "accept"}
    return {"repair": "MOCK", "evidence": []}


def make_adapter(
    profile: Optional[str],
    *,
    mock: bool = False,
    allow_paid_apis: bool = False,
) -> LLMAdapter:
    if mock:
        return MockLLMAdapter(scripted_mock, model_id="mock:experiment")
    if profile in {"strong", "conference"} and not allow_paid_apis:
        raise LLMConfigurationError(
            "paid commercial API profiles are disabled; pass "
            "--allow-paid-apis only when explicitly authorised"
        )
    return resolve_adapter_from_env(profile)


def _method(name: str, config: ExperimentConfig):
    if name == "llm_only":
        return DirectKnowledgeMethod(
            "none",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "policy_only":
        return DirectKnowledgeMethod(
            "policy",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "dkb_only":
        return StrategyMethod(
            "mediation",
            knowledge_mode="prepared_dkb",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "prepared_dkb_only":
        return StrategyMethod(
            "mediation",
            knowledge_mode="prepared_dkb",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "acquired_dkb_only":
        return StrategyMethod(
            "mediation",
            knowledge_mode="acquired_dkb",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "cl_only":
        return StrategyMethod(
            "mediation",
            knowledge_mode="cl",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "both_direct":
        return DirectKnowledgeMethod(
            "both",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "conference":
        return StrategyMethod(
            "parallel",
            knowledge_mode="both",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "evidence_parallel":
        return StrategyMethod(
            "evidence_parallel",
            knowledge_mode="both",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name in {"sequential", "role_aware"}:
        return StrategyMethod(
            name,
            knowledge_mode="both",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name in {"mediation", "full"}:
        return StrategyMethod(
            "mediation",
            knowledge_mode="both",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "full_acquired":
        return StrategyMethod(
            "mediation",
            knowledge_mode="full_acquired",
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    if name == "parallel_generic_check":
        return ParallelGenericVerificationMethod(
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
    raise ValueError(f"unknown experiment method: {name}")


async def evaluate_method(
    method,
    bundle: DatasetBundle,
    model: Optional[LLMAdapter],
    *,
    top_k_rules: int = 5,
    top_k_cases: int = 5,
) -> List[Prediction]:
    retriever = KnowledgeRetriever()
    full_knowledge = KnowledgeBase(
        rules=list(bundle.pools.rules), cases=list(bundle.pools.cases)
    )
    predictions: List[Prediction] = []
    for cell in bundle.test_cells:
        if hasattr(method, "aevaluate"):
            prediction = await method.aevaluate(
                cell,
                bundle.pools,
                model,
                dataset_name=bundle.dataset.name,
                full_knowledge=full_knowledge,
                retriever=retriever,
            )
        else:
            prediction = method.evaluate(
                cell,
                bundle.pools,
                dataset_name=bundle.dataset.name,
                full_knowledge=full_knowledge,
                retriever=retriever,
            )
        prediction.group_id = bundle.group_by_cell.get(cell.cell_id, "")
        prediction.snapshot_id = bundle.pools.diagnostics.get("snapshot_id")
        prediction.mock = bool(
            model is not None and getattr(model, "provider", "") == "mock"
        )
        predictions.append(prediction)
    return predictions


async def run_e1_e2(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    model: Optional[LLMAdapter],
    *,
    model_name: str,
    output_dir: Path,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    predictions_by_method: Dict[str, List[Prediction]] = {}
    method_models = {name: _method(name, config) for name in set(config.methods_e1 + config.methods_e2)}
    for name in config.methods_e1 + config.methods_e2:
        if name in results:
            continue
        method = method_models[name]
        predictions = await evaluate_method(
            method,
            bundle,
            model,
            top_k_rules=config.top_k_rules,
            top_k_cases=config.top_k_cases,
        )
        predictions_by_method[name] = predictions
        metrics = compute_metrics(predictions)
        metrics["mock"] = config.mock
        metrics["model"] = model_name
        results[name] = metrics
        method_dir = output_dir / bundle.dataset.name / model_name
        write_predictions_jsonl(
            predictions, method_dir / f"{name}.jsonl"
        )
        write_predictions_csv(predictions, method_dir / f"{name}.csv")
        write_metrics_json(metrics, method_dir / f"{name}_metrics.json")

    accuracies = {
        "llm_only": (results.get("llm_only", {}).get("accuracy") or 0.0),
        "dkb": (
            results.get("prepared_dkb_only", {}).get("accuracy")
            or results.get("dkb_only", {}).get("accuracy")
            or 0.0
        ),
        "cl": (results.get("cl_only", {}).get("accuracy") or 0.0),
        "both": (
            results.get("full", {}).get("accuracy")
            or results.get("both_direct", {}).get("accuracy")
            or 0.0
        ),
    }
    if all(
        key in results
        for key in ["llm_only"]
    ) and (("prepared_dkb_only" in results) or ("dkb_only" in results)) and "cl_only" in results:
        results["e1_dual_source_gain"] = dual_source_gain(
            accuracies["llm_only"],
            accuracies["dkb"],
            accuracies["cl"],
            accuracies["both"],
        )
    if "mediation" in predictions_by_method and "conference" in predictions_by_method:
        results["mediation_vs_conference_mcnemar"] = mcnemar_test(
            predictions_by_method["mediation"],
            predictions_by_method["conference"],
        )
        results["mediation_vs_conference_bootstrap"] = cluster_bootstrap_ci(
            predictions_by_method["mediation"],
            predictions_by_method["conference"],
            group_key="group_id",
            resamples=1000,
            seed=config.seed,
        )
    if "role_aware" in predictions_by_method and "conference" in predictions_by_method:
        results["role_aware_vs_conference_mcnemar"] = mcnemar_test(
            predictions_by_method["role_aware"],
            predictions_by_method["conference"],
        )
        results["role_aware_vs_conference_bootstrap"] = cluster_bootstrap_ci(
            predictions_by_method["role_aware"],
            predictions_by_method["conference"],
            group_key="group_id",
            resamples=1000,
            seed=config.seed,
        )
    curves = {
        name: predictions_by_method[name]
        for name in ["mediation", "sequential", "conference", "role_aware", "parallel_generic_check"]
        if name in predictions_by_method
    }
    if curves:
        plot_path = plot_risk_coverage(
            curves, output_dir / bundle.dataset.name / model_name / "risk_coverage.png"
        )
        if plot_path is not None:
            results["risk_coverage_plot"] = str(plot_path)
        results["risk_coverage"] = {
            name: risk_coverage_curve(predictions, points=21)
            for name, predictions in curves.items()
        }
    results["mock"] = config.mock
    results["model"] = model_name
    results["dataset"] = bundle.dataset.name
    results["snapshot_id"] = bundle.pools.diagnostics.get("snapshot_id")
    results["model_profile"] = getattr(model, "provider", None) if model is not None else None
    results["model_id"] = model.model_id if model is not None else None
    return results


def _activate_candidate(candidate, *, naive: bool) -> Optional[Rule]:
    rule = candidate.proposed_rule.model_copy(deep=True)
    rule.status = "active"
    rule.updated_at = utc_now()
    rule.metadata = dict(rule.metadata or {})
    rule.metadata["experiment_activation"] = (
        "naive_promotion" if naive else "validated_promotion"
    )
    if naive:
        rule.certification = {}
        return rule
    report = candidate.validation
    if report is None or not report.passed:
        return None
    rule.certification = {
        "certified": bool(
            report.held_out_precision is not None
            and report.held_out_precision >= 0.95
            and report.preservation_checked
            and not report.preservation_violations
        ),
        "repair_precision": report.held_out_precision,
        "clean_value_preservation": bool(
            report.preservation_checked and not report.preservation_violations
        ),
        "validation_source": "grouped_holdout",
        "validation_case_ids": list(report.validation_case_ids),
        "validation_applications": report.validation_applications,
    }
    rule.metadata["support_count"] = report.support
    return rule


def _test_preservation(
    rules: Sequence[Rule],
    dataset: BenchmarkDataset,
    manifest: SplitManifest,
) -> Dict[str, Any]:
    rows = sorted(row_indices_for_split(manifest, "test"))
    checked = 0
    changed = 0
    examples: List[Dict[str, Any]] = []
    by_column: Dict[str, int] = {}
    for rule in rules:
        if rule.transformation is None:
            continue
        values = dataset.clean_values_by_column.get(rule.column, [])
        for row_index in rows:
            if row_index >= len(values):
                continue
            value = values[row_index]
            if not rule_applies(
                rule,
                column=rule.column,
                dataset=dataset.name,
                value=value,
                context={},
            ):
                continue
            checked += 1
            result = apply_transformation(
                rule.transformation, value, {}, rule_id=rule.rule_id
            )
            if result.status == "applied" and result.value != value:
                changed += 1
                by_column[rule.column] = by_column.get(rule.column, 0) + 1
                if len(examples) < 10:
                    examples.append(
                        {
                            "column": rule.column,
                            "rule_id": rule.rule_id,
                            "clean_value": value,
                            "changed_to": result.value,
                        }
                    )
    return {
        "clean_values_checked": checked,
        "unsafe_changes": changed,
        "unsafe_change_rate": changed / checked if checked else None,
        "by_column": by_column,
        "examples": examples,
    }


def _signature_set(cases: Sequence[Case]) -> set:
    signatures = set()
    for case in cases:
        for spec in infer_transformations(
            case.dirty_value, case.corrected_value
        ):
            if spec.kind == "exact_value_mapping":
                continue
            signatures.add(
                (
                    spec.kind,
                    json.dumps(spec.params, sort_keys=True, default=str),
                )
            )
    return signatures


def _seen_pattern_ids(
    bundle: DatasetBundle,
) -> set:
    train_signatures = _signature_set(bundle.pools.cases)
    seen = set()
    for cell in bundle.test_cells:
        for spec in infer_transformations(cell.dirty_value, cell.clean_value):
            if spec.kind == "exact_value_mapping":
                continue
            signature = (
                spec.kind,
                json.dumps(spec.params, sort_keys=True, default=str),
            )
            if signature in train_signatures:
                seen.add(cell.cell_id)
                break
    return seen


def _evaluate_deterministic(
    method,
    bundle: DatasetBundle,
    *,
    rules: Optional[Sequence[Rule]] = None,
    cases: Optional[Sequence[Case]] = None,
) -> List[Prediction]:
    retriever = KnowledgeRetriever()
    full_knowledge = KnowledgeBase(
        rules=list(bundle.pools.rules), cases=list(bundle.pools.cases)
    )
    predictions: List[Prediction] = []
    for cell in bundle.test_cells:
        prediction = method.evaluate(
            cell,
            bundle.pools,
            dataset_name=bundle.dataset.name,
            full_knowledge=full_knowledge,
            retriever=retriever,
            rules=rules,
            cases=cases,
        )
        prediction.group_id = bundle.group_by_cell.get(cell.cell_id, "")
        predictions.append(prediction)
    return predictions


def run_offline_promotion(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    *,
    output_dir: Path,
) -> Dict[str, Any]:
    """Deterministic E3/E4 audit that requires no LLM."""

    dataset = bundle.dataset
    manifest = bundle.manifest
    dev_clean = _clean_value_entries(dataset, manifest, "dev")
    report: Dict[str, Any] = {
        "dataset": dataset.name,
        "mock": False,
        "budgets": {},
        "blocked": [],
        "executed": [],
    }
    for budget in config.e3_budgets:
        pools = build_knowledge_pools(
            dataset, manifest, cl_per_column=budget
        )
        rules, diagnostics = certify_rules_on_dev(
            pools.rules, dataset, manifest
        )
        pools.rules = rules
        budget_dir = output_dir / dataset.name / f"budget_{budget}"
        budget_dir.mkdir(parents=True, exist_ok=True)

        naive_candidates, _, _, _ = discover_candidates(
            pools.cases,
            thresholds=DEFAULT_THRESHOLDS,
            active_rules=[],
            clean_values=dev_clean,
            validate=False,
        )
        validated_candidates, _, _, _ = discover_candidates(
            pools.cases,
            thresholds=DEFAULT_THRESHOLDS,
            active_rules=pools.rules,
            clean_values=dev_clean,
            validate=True,
        )
        _write_models_jsonl(
            budget_dir / "candidates_naive.jsonl", naive_candidates
        )
        _write_models_jsonl(
            budget_dir / "candidates_validated.jsonl", validated_candidates
        )

        naive_rules = [
            rule
            for candidate in naive_candidates
            if (rule := _activate_candidate(candidate, naive=True)) is not None
        ]
        validated_rules = [
            rule
            for candidate in validated_candidates
            if (rule := _activate_candidate(candidate, naive=False)) is not None
        ]

        # Persist and audit the promotion decisions in budget-local stores.
        # Naive and validated baselines use separate stores because they may
        # propose the same rule id for different evidence regimes.
        validated_store = ResearchStore(budget_dir / "store_validated.db")
        naive_store = ResearchStore(budget_dir / "store_naive.db")
        for store in (validated_store, naive_store):
            for case in pools.cases:
                store.save_case(case, actor="experiment", action="seed_cl")
            for rule in pools.rules:
                store.save_rule(rule, actor="experiment", action="seed_dkb")
        for candidate in validated_candidates:
            validated_store.save_candidate(
                candidate, actor="experiment", action="discover_validated"
            )
        for candidate in naive_candidates:
            naive_store.save_candidate(
                candidate, actor="experiment", action="discover_naive"
            )
        for candidate in naive_candidates:
            rule = _activate_candidate(candidate, naive=True)
            if rule is not None:
                naive_store.save_rule(
                    rule, actor="experiment", action="naive_promotion"
                )
        for candidate in validated_candidates:
            if candidate.validation is not None and candidate.validation.passed:
                try:
                    approve_candidate(
                        validated_store, candidate.candidate_id, actor="experiment"
                    )
                except PromotionError:
                    pass
        validated_store.close()
        naive_store.close()

        variants: Dict[str, Tuple[List[Rule], List[Case]]] = {
            "dkb_only": (list(pools.rules), []),
            "dkb_plus_cl_cases": (list(pools.rules), list(pools.cases)),
            "naive_promotion": (list(pools.rules) + naive_rules, []),
            "validated_promotion": (
                list(pools.rules) + validated_rules,
                [],
            ),
            "validated_fast_path": (
                [
                    rule
                    for rule in list(pools.rules) + validated_rules
                    if rule_is_certified(rule)
                ],
                [],
            ),
        }
        seen_ids = _seen_pattern_ids(bundle)
        budget_report: Dict[str, Any] = {
            "cl_cases": len(pools.cases),
            "dkb_rules": len(pools.rules),
            "naive_candidates": len(naive_candidates),
            "naive_rules": len(naive_rules),
            "validated_candidates": len(validated_candidates),
            "validated_rules": len(validated_rules),
            "certification": diagnostics,
            "seen_pattern_cells": len(seen_ids),
            "variants": {},
        }
        for variant_name, (variant_rules, variant_cases) in variants.items():
            if variant_cases:
                method = HybridDeterministicMethod()
            else:
                method = RulesOnlyMethod()
            predictions = _evaluate_deterministic(
                method,
                bundle,
                rules=variant_rules,
                cases=variant_cases,
            )
            metrics = compute_metrics(predictions)
            metrics["mock"] = False
            metrics["variant"] = variant_name
            metrics["active_rule_count"] = len(variant_rules)
            metrics["preservation"] = _test_preservation(
                variant_rules, dataset, manifest
            )
            seen_predictions = [
                item for item in predictions if item.cell_id in seen_ids
            ]
            metrics["seen_pattern_unseen_value"] = compute_metrics(
                seen_predictions
            )
            variant_dir = budget_dir / variant_name
            write_predictions_jsonl(predictions, variant_dir / "predictions.jsonl")
            write_predictions_csv(predictions, variant_dir / "predictions.csv")
            write_metrics_json(metrics, variant_dir / "metrics.json")
            budget_report["variants"][variant_name] = metrics
            report["executed"].append(
                f"{dataset.name}:budget={budget}:{variant_name}"
            )
        report["budgets"][str(budget)] = budget_report

    report["blocked"].extend(
        [
            "E1/E2 model-backed comparisons: no permitted model endpoint was "
            "used in this offline run.",
            "Rayyan is not present in the repository; the AddressTable US subset is "
            "available, while the DE/CH/AT diagnostic is not.",
            "External Baran baseline: implementation/protocol unavailable.",
        ]
    )
    write_metrics_json(
        report, output_dir / dataset.name / "offline_promotion_report.json"
    )
    return report


async def run_mock_smoke(
    config: ExperimentConfig,
    *,
    output_dir: Path,
) -> Dict[str, Any]:
    """Software smoke test with a mock adapter.  Metrics are NOT evidence."""

    report: Dict[str, Any] = {
        "mock": True,
        "note": (
            "MOCK SOFTWARE SMOKE TEST. Predictions were produced by a mock "
            "adapter and are not empirical model results."
        ),
        "datasets": {},
    }
    for spec in config.datasets:
        try:
            bundle = prepare_bundle(
                spec,
                output_dir=output_dir,
                cl_per_column=config.cl_per_column,
                max_test_cells=config.max_test_cells,
            )
        except DatasetUnavailable as exc:
            report["datasets"][spec.name] = {"blocked": str(exc)}
            continue
        adapter = make_adapter(None, mock=True)
        report["datasets"][spec.name] = await run_e1_e2(
            bundle,
            config,
            adapter,
            model_name="mock",
            output_dir=output_dir,
        )
    write_metrics_json(report, output_dir / "mock_smoke_report.json")
    return report


async def run_e1_e2_config(
    config: ExperimentConfig,
    *,
    output_dir: Path,
    profile: Optional[str],
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "mock": False,
        "datasets": {},
        "blocked": [],
        "executed": [],
    }
    try:
        adapter = make_adapter(
            profile,
            mock=config.mock,
            allow_paid_apis=config.allow_paid_apis,
        )
    except LLMConfigurationError as exc:
        report["blocked"].append(str(exc))
        write_metrics_json(report, output_dir / "e1_e2_report.json")
        return report
    for spec in config.datasets:
        try:
            bundle = prepare_bundle(
                spec,
                output_dir=output_dir,
                cl_per_column=config.cl_per_column,
                max_test_cells=config.max_test_cells,
            )
        except DatasetUnavailable as exc:
            report["datasets"][spec.name] = {"blocked": str(exc)}
            continue
        result = await run_e1_e2(
            bundle,
            config,
            adapter,
            model_name=profile or "configured",
            output_dir=output_dir,
        )
        report["datasets"][spec.name] = result
        report["executed"].append(spec.name)
    report["baselines"] = {
        name: status.model_dump()
        for name, status in discover_external_baselines().items()
    }
    write_metrics_json(report, output_dir / "e1_e2_report.json")
    return report


def _wrong_cl_cases(cases: Sequence[Case], fraction: float) -> List[Case]:
    step = max(1, int(round(1.0 / max(fraction, 0.01))))
    result: List[Case] = []
    for index, case in enumerate(sorted(cases, key=lambda item: item.case_id)):
        copy = case.model_copy(deep=True)
        if index % step == 0:
            copy.corrected_value = copy.corrected_value + "__SYNTHETIC_ERROR__"
            copy.metadata = dict(copy.metadata or {})
            copy.metadata["synthetic_corruption"] = "wrong_cl_label"
        result.append(copy)
    return result


def run_offline_robustness(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    *,
    output_dir: Path,
) -> Dict[str, Any]:
    """Deterministic E4 variants; synthetic corruption is explicitly labelled."""

    dataset = bundle.dataset
    manifest = bundle.manifest
    pools = build_knowledge_pools(dataset, manifest, cl_per_column=20)
    rules, diagnostics = certify_rules_on_dev(pools.rules, dataset, manifest)
    pools.rules = rules
    dev_clean = _clean_value_entries(dataset, manifest, "dev")
    validated_candidates, _, _, _ = discover_candidates(
        pools.cases,
        thresholds=DEFAULT_THRESHOLDS,
        active_rules=pools.rules,
        clean_values=dev_clean,
        validate=True,
    )
    validated_rules = [
        rule
        for candidate in validated_candidates
        if (rule := _activate_candidate(candidate, naive=False)) is not None
    ]
    base_rules = list(pools.rules) + validated_rules

    variants: Dict[str, List[Rule]] = {
        "baseline_validated": base_rules,
        "dkb_dropout_50": list(pools.rules[::2]) + validated_rules,
    }
    case_rule = next(
        (
            rule
            for rule in pools.rules
            if rule.transformation is not None
            and rule.transformation.kind == "case_normalization"
        ),
        None,
    )
    if case_rule is not None:
        mode = str(case_rule.transformation.params.get("mode", "upper"))
        opposite = "lower" if mode != "lower" else "upper"
        conflict = Rule(
            rule_id="synthetic-conflicting-rule",
            column=case_rule.column,
            dataset_scope=case_rule.dataset_scope,
            description="Synthetic conflicting rule for E4.",
            rule_type="executable",
            transformation=TransformSpec(
                kind="case_normalization", params={"mode": opposite}
            ),
            origin="manual",
            status="active",
            metadata={"synthetic_corruption": "conflicting_rule"},
        )
        variants["conflicting_rule"] = base_rules + [conflict]

    if case_rule is not None:
        probe = case_rule.model_copy(deep=True)
        probe.rule_id = "synthetic-context-scoped-rule"
        probe.context_scope = {"country": "DE"}
        probe.metadata = dict(probe.metadata or {})
        probe.metadata["synthetic_corruption"] = "context_scope_probe"
        variants["context_scope_probe"] = base_rules + [probe]

    for label, fraction in (("wrong_cl_10", 0.10), ("wrong_cl_20", 0.20)):
        corrupted = _wrong_cl_cases(pools.cases, fraction)
        candidates, _, _, _ = discover_candidates(
            corrupted,
            thresholds=DEFAULT_THRESHOLDS,
            active_rules=pools.rules,
            clean_values=dev_clean,
            validate=True,
        )
        corrupted_rules = [
            rule
            for candidate in candidates
            if (rule := _activate_candidate(candidate, naive=False)) is not None
        ]
        variants[label] = list(pools.rules) + corrupted_rules

    report: Dict[str, Any] = {
        "dataset": dataset.name,
        "mock": False,
        "certification": diagnostics,
        "variants": {},
        "blocked": [
            "top-k retrieval sensitivity and repeated stochastic runs require "
            "a permitted model endpoint and were not executed.",
            "The AddressTable DE/CH/AT diagnostic is not available; the US subset is included.",
            "Baran external baseline is unavailable.",
        ],
        "notes": [
            "wrong_cl_* variants inject explicit synthetic label noise and are "
            "not natural error prevalence.",
            "context_scope_probe is a controlled synthetic scope mismatch.",
        ],
    }
    for name, variant_rules in variants.items():
        predictions = _evaluate_deterministic(
            RulesOnlyMethod(), bundle, rules=variant_rules, cases=[]
        )
        metrics = compute_metrics(predictions)
        metrics["variant"] = name
        metrics["active_rule_count"] = len(variant_rules)
        metrics["preservation"] = _test_preservation(
            variant_rules, dataset, manifest
        )
        variant_dir = output_dir / dataset.name / name
        write_predictions_jsonl(predictions, variant_dir / "predictions.jsonl")
        write_predictions_csv(predictions, variant_dir / "predictions.csv")
        write_metrics_json(metrics, variant_dir / "metrics.json")
        report["variants"][name] = metrics
    write_metrics_json(
        report, output_dir / dataset.name / "offline_robustness_report.json"
    )
    return report


def run_prepare(
    config: ExperimentConfig,
    *,
    output_dir: Path,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "mock": False,
        "datasets": {},
        "blocked": [],
        "baselines": {
            name: status.model_dump()
            for name, status in discover_external_baselines().items()
        },
    }
    for spec in config.datasets:
        try:
            bundle = prepare_bundle(
                spec,
                output_dir=output_dir,
                cl_per_column=config.cl_per_column,
                max_test_cells=config.max_test_cells,
            )
        except DatasetUnavailable as exc:
            report["datasets"][spec.name] = {"available": False, "reason": str(exc)}
            report["blocked"].append(str(exc))
            continue
        report["datasets"][spec.name] = {
            "available": True,
            "dirty_cells": len(bundle.dataset.cells),
            "test_cells": len(bundle.test_cells),
            "dev_cells": len(bundle.dev_cells),
            "cl_cases": len(bundle.pools.cases),
            "dkb_rules": len(bundle.pools.rules),
            "source_hashes": bundle.dataset.source_hashes,
            "certification": bundle.pools.diagnostics.get("certification", {}),
            "manifest": str(
                bundle.dataset_dir / "split_manifest.json"
            ),
        }
    write_metrics_json(
        report, output_dir / "dataset_preparation_report.json"
    )
    return report


def _default_datasets(base_dir: Path, names: Sequence[str]) -> List[DatasetSpec]:
    specs = default_dataset_specs(base_dir)
    return [specs[name] for name in names if name in specs]


async def main_async(args) -> Dict[str, Any]:
    base = Path(args.base_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if args.mode == "mock-smoke":
        config = ExperimentConfig(
            name="mock-smoke",
            output_dir=str(output_dir / "mock_smoke"),
            datasets=_default_datasets(base, ["hospital"]),
            max_test_cells=10,
            cl_per_column=8,
            mock=True,
            preset="mock-smoke",
        )
        return await run_mock_smoke(
            config, output_dir=output_dir / "mock_smoke"
        )

    config = (
        ExperimentConfig(**json.loads(Path(args.config).read_text(encoding="utf-8")))
        if args.config
        else default_config(base)
    )
    config.output_dir = str(output_dir)
    if args.datasets:
        names = [name.strip() for name in args.datasets.split(",") if name.strip()]
        config.datasets = _default_datasets(base, names)
    if args.max_test_cells is not None:
        config.max_test_cells = args.max_test_cells

    if args.mode == "prepare":
        return run_prepare(config, output_dir=output_dir)
    if args.mode == "offline-promotion":
        report = {"mock": False, "datasets": {}, "blocked": [], "executed": []}
        for spec in config.datasets:
            try:
                bundle = prepare_bundle(
                    spec,
                    output_dir=output_dir,
                    cl_per_column=config.cl_per_column,
                    max_test_cells=config.max_test_cells,
                )
            except DatasetUnavailable as exc:
                report["datasets"][spec.name] = {"blocked": str(exc)}
                report["blocked"].append(str(exc))
                continue
            report["datasets"][spec.name] = run_offline_promotion(
                bundle, config, output_dir=output_dir
            )
            report["executed"].append(spec.name)
        write_metrics_json(
            report, output_dir / "offline_promotion_summary.json"
        )
        return report
    if args.mode == "offline-robustness":
        report = {"mock": False, "datasets": {}, "blocked": [], "executed": []}
        for spec in config.datasets:
            try:
                bundle = prepare_bundle(
                    spec,
                    output_dir=output_dir,
                    cl_per_column=config.cl_per_column,
                    max_test_cells=config.max_test_cells,
                )
            except DatasetUnavailable as exc:
                report["datasets"][spec.name] = {"blocked": str(exc)}
                report["blocked"].append(str(exc))
                continue
            report["datasets"][spec.name] = run_offline_robustness(
                bundle, config, output_dir=output_dir
            )
            report["executed"].append(spec.name)
        write_metrics_json(
            report, output_dir / "offline_robustness_summary.json"
        )
        return report
    if args.mode == "e1-e2":
        return await run_e1_e2_config(
            config, output_dir=output_dir, profile=args.profile
        )
    raise ValueError(f"unknown mode: {args.mode}")


def main() -> None:
    configure_research_logging()
    parser = argparse.ArgumentParser(
        description="AstraClean-RAG journal experiment runner"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "prepare",
            "mock-smoke",
            "offline-promotion",
            "offline-robustness",
            "e1-e2",
        ],
        default="prepare",
    )
    parser.add_argument("--base-dir", default=str(repo_root()))
    parser.add_argument(
        "--output-dir", default=str(repo_root() / "experiments" / "outputs")
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--max-test-cells", type=int, default=None)
    parser.add_argument(
        "--profile",
        default=os.getenv("RESEARCH_DEFAULT_MODEL_PROFILE", "local_small"),
    )
    parser.add_argument("--allow-paid-apis", action="store_true")
    args = parser.parse_args()
    report = asyncio.run(main_async(args))
    print(json.dumps(report, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
