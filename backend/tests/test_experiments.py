import csv
import json
from pathlib import Path

import pytest

from research.experiments.baselines import discover_external_baselines
from research.experiments.datasets import (
    DatasetUnavailable,
    classify_error,
    default_dataset_specs,
    load_benchmark_dataset,
)
from research.experiments.knowledge_builder import (
    KnowledgePools,
    build_knowledge_pools,
    certify_rules_on_dev,
)
from research.experiments.methods import _subset
from research.experiments.metrics import (
    Prediction,
    cluster_bootstrap_ci,
    compute_metrics,
    holm_adjust,
    mcnemar_test,
    risk_at_coverage,
    write_predictions_csv,
    write_predictions_jsonl,
)
from research.experiments.runner import (
    ExperimentConfig,
    LeakageError,
    assert_no_reference_leakage,
    prepare_bundle,
    run_e1_e2,
    run_offline_promotion,
    run_offline_robustness,
    scripted_mock,
)
from research.experiments.splits import (
    assert_no_leakage,
    build_split_manifest,
    cells_for_split,
)
from research.knowledge import KnowledgeRepository, KnowledgeRetriever
from research.llm import MockLLMAdapter
from research.models import Case, Rule  # noqa: F401
from research.service import ResearchRepairService
from research.traces import TraceStore
from research.experiments.datasets import DatasetSpec

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_tiny_dataset(tmp_path: Path, rows: int = 60):
    dirty = tmp_path / "dirty.csv"
    clean = tmp_path / "clean.csv"
    with dirty.open("w", newline="", encoding="utf-8") as dirty_handle, clean.open(
        "w", newline="", encoding="utf-8"
    ) as clean_handle:
        dirty_writer = csv.writer(dirty_handle)
        clean_writer = csv.writer(clean_handle)
        dirty_writer.writerow(["id", "state", "code"])
        clean_writer.writerow(["id", "state", "code"])
        for index in range(rows):
            dirty_writer.writerow([index, f"st{index}", f"cd{index}"])
            clean_writer.writerow([index, f"ST{index}", f"CD{index}"])
    return DatasetSpec(
        name="tiny",
        dirty_path=str(dirty),
        clean_path=str(clean),
        entity_column="id",
        context_columns=["code"],
    )


def test_error_taxonomy_examples():
    assert classify_error("", "Ohio") == "missing"
    assert classify_error("N/A", "") == "null_format"
    assert classify_error("ATLANTA", "Atlanta") == "capitalization"
    assert classify_error("U.S.A.", "USA") == "special_characters"
    assert classify_error("12.0 oz", "12.0") == "unit_format"
    assert classify_error("1907", "01907") == "numeric_format"
    assert classify_error("Main St", "Main Street") == "abbreviation"
    assert classify_error("Portlnd", "Portland") == "typo"
    assert classify_error("VA Clinic", "Outpatient Clinic") == "word_substitution"


def test_available_and_unavailable_datasets():
    specs = default_dataset_specs(REPO_ROOT)
    for name in ["beers", "hospital", "tax"]:
        dataset = load_benchmark_dataset(specs[name], base_dir=REPO_ROOT)
        assert dataset.cells
        assert dataset.row_count > 0
        assert dataset.paired_columns
        assert dataset.source_hashes
    with pytest.raises(DatasetUnavailable):
        load_benchmark_dataset(specs["rayyan"], base_dir=REPO_ROOT)


def test_split_manifest_has_no_leakage():
    specs = default_dataset_specs(REPO_ROOT)
    dataset = load_benchmark_dataset(specs["hospital"], base_dir=REPO_ROOT)
    manifest = build_split_manifest(dataset)
    assert manifest.strategy in {"entity", "dirty"}
    assert cells_for_split(manifest, "train")
    assert cells_for_split(manifest, "dev")
    assert cells_for_split(manifest, "test")
    assert_no_leakage(manifest)


def test_knowledge_builder_uses_training_rows_only(tmp_path):
    spec = _write_tiny_dataset(tmp_path)
    bundle = prepare_bundle(
        spec, output_dir=tmp_path / "out", cl_per_column=20
    )
    train_rows = set(bundle.pools.train_row_indices)
    test_rows = {cell.row_index for cell in bundle.test_cells}
    assert train_rows.isdisjoint(test_rows)
    test_cell_ids = {cell.cell_id for cell in bundle.test_cells}
    for case in bundle.pools.cases:
        assert case.metadata.get("cell_id") not in test_cell_ids
        assert case.metadata.get("split") == "train"
        assert case.validation_source == "oracle_simulation"
    assert_no_reference_leakage(bundle)


def test_leakage_guard_detects_test_cell_in_cl(tmp_path):
    spec = _write_tiny_dataset(tmp_path)
    bundle = prepare_bundle(
        spec, output_dir=tmp_path / "out", cl_per_column=20
    )
    test_cell = bundle.test_cells[0]
    bundle.pools.cases.append(
        Case(
            case_id="leak",
            column=test_cell.column,
            dirty_value=test_cell.dirty_value,
            corrected_value=test_cell.clean_value,
            dataset_scope=bundle.dataset.name,
            metadata={"cell_id": test_cell.cell_id, "split": "train"},
        )
    )
    with pytest.raises(LeakageError):
        assert_no_reference_leakage(bundle)


def _prediction(cell_id, gold, predicted, *, routing="suggest", score=0.9, group="g1"):
    return Prediction(
        dataset="demo",
        cell_id=cell_id,
        group_id=group,
        column="state",
        dirty_value="x",
        gold_value=gold,
        predicted_value=predicted,
        routing=routing,
        score=score,
    )


def test_metrics_and_risk_coverage():
    predictions = [
        _prediction("a", "A", "A", score=0.9),
        _prediction("b", "B", "X", routing="review", score=0.5),
        _prediction("c", "C", "C", score=0.8),
        _prediction("d", "D", None, routing="review", score=0.1),
    ]
    metrics = compute_metrics(predictions)
    assert metrics["accuracy"] == 0.5
    assert metrics["review_rate"] == 0.5
    assert metrics["incorrect_accepted"] == 0
    assert metrics["wrong_repair_capture"] == 1.0
    assert risk_at_coverage(predictions, 0.5) == 0.0
    assert metrics["aurc"] is not None


def test_unchanged_prediction_counts_as_abstention_for_precision():
    unchanged = Prediction(
        dataset="demo",
        cell_id="u",
        group_id="g1",
        column="state",
        dirty_value="A",
        gold_value="A",
        predicted_value="A",
        routing="suggest",
        score=0.9,
    )
    changed = Prediction(
        dataset="demo",
        cell_id="c",
        group_id="g2",
        column="state",
        dirty_value="b",
        gold_value="B",
        predicted_value="B",
        routing="suggest",
        score=0.9,
    )
    metrics = compute_metrics([unchanged, changed])
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0


def test_paired_statistics():
    a = [
        _prediction("1", "A", "A", group="g1"),
        _prediction("2", "B", "B", group="g2"),
        _prediction("3", "C", "X", group="g3"),
        _prediction("4", "D", "X", group="g4"),
    ]
    b = [
        _prediction("1", "A", "A", group="g1"),
        _prediction("2", "B", "X", group="g2"),
        _prediction("3", "C", "C", group="g3"),
        _prediction("4", "D", "X", group="g4"),
    ]
    result = mcnemar_test(a, b)
    assert result["a_only_correct"] == 1
    assert result["b_only_correct"] == 1
    assert 0.0 <= result["p_value"] <= 1.0
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert all(value <= 1.0 for value in adjusted)
    bootstrap = cluster_bootstrap_ci(a, b, resamples=50, seed=1)
    assert bootstrap["groups"] >= 2
    assert bootstrap["ci_low"] is not None


def test_prediction_exports(tmp_path):
    predictions = [_prediction("a", "A", "A")]
    jsonl = write_predictions_jsonl(predictions, tmp_path / "p.jsonl")
    csv_path = write_predictions_csv(predictions, tmp_path / "p.csv")
    assert jsonl.exists() and csv_path.exists()
    assert json.loads(jsonl.read_text().splitlines()[0])["cell_id"] == "a"


def test_acquired_dkb_only_excludes_originating_cl():
    prepared = Rule(rule_id="prepared", column="state")
    acquired = Rule(rule_id="acquired", column="state")
    case = Case(
        case_id="case-1",
        column="state",
        dirty_value="al",
        corrected_value="AL",
        dataset_scope="demo",
    )
    pools = KnowledgePools(
        dataset="demo",
        rules=[prepared],
        acquired_rules=[acquired],
        cases=[case],
    )
    acquired_only = _subset(pools, "acquired_dkb")
    assert [rule.rule_id for rule in acquired_only.rules] == ["acquired"]
    assert acquired_only.cases == []

    full = _subset(pools, "full")
    assert [rule.rule_id for rule in full.rules] == ["prepared"]
    assert [item.case_id for item in full.cases] == ["case-1"]


async def test_mock_e1_e2_runner_is_labelled_mock(tmp_path):
    spec = _write_tiny_dataset(tmp_path, rows=30)
    bundle = prepare_bundle(
        spec, output_dir=tmp_path / "out", cl_per_column=10, max_test_cells=6
    )
    assert bundle.pools.diagnostics.get("snapshot_id")
    assert (
        bundle.dataset_dir / "knowledge" / "snapshot.json"
    ).exists()
    config = ExperimentConfig(
        name="mock",
        datasets=[spec],
        max_test_cells=6,
        mock=True,
    )
    adapter = MockLLMAdapter(scripted_mock, model_id="mock:test")
    report = await run_e1_e2(
        bundle,
        config,
        adapter,
        model_name="mock",
        output_dir=tmp_path / "out",
    )
    assert report["mock"] is True
    assert "llm_only" in report
    assert "role_aware" in report
    assert report["llm_only"]["llm_calls"] == 6
    assert (tmp_path / "out" / "tiny" / "mock" / "role_aware.jsonl").exists()


def test_offline_promotion_runner_runs_on_tiny_dataset(tmp_path):
    spec = _write_tiny_dataset(tmp_path, rows=60)
    bundle = prepare_bundle(
        spec, output_dir=tmp_path / "out", cl_per_column=20
    )
    config = ExperimentConfig(
        name="offline",
        datasets=[spec],
        e3_budgets=[20],
        cl_per_column=20,
        max_test_cells=20,
    )
    report = run_offline_promotion(
        bundle, config, output_dir=tmp_path / "out"
    )
    assert report["mock"] is False
    assert "20" in report["budgets"]
    budget = report["budgets"]["20"]
    assert set(budget["variants"]) == {
        "dkb_only",
        "dkb_plus_cl_cases",
        "naive_promotion",
        "validated_promotion",
        "validated_fast_path",
    }
    assert (tmp_path / "out" / "tiny" / "budget_20" / "naive_promotion" / "metrics.json").exists()
    assert (tmp_path / "out" / "tiny" / "budget_20" / "store_validated.db").exists()


def test_offline_robustness_runner_runs_on_tiny_dataset(tmp_path):
    spec = _write_tiny_dataset(tmp_path, rows=60)
    bundle = prepare_bundle(
        spec, output_dir=tmp_path / "out", cl_per_column=20
    )
    config = ExperimentConfig(
        name="robustness",
        datasets=[spec],
        cl_per_column=20,
        max_test_cells=20,
    )
    report = run_offline_robustness(
        bundle, config, output_dir=tmp_path / "out"
    )
    variants = report["variants"]
    assert "baseline_validated" in variants
    assert "dkb_dropout_50" in variants
    assert "wrong_cl_10" in variants
    assert "wrong_cl_20" in variants
    assert "conflicting_rule" in variants
    assert (tmp_path / "out" / "tiny" / "wrong_cl_10" / "metrics.json").exists()
    assert report["blocked"]


def test_external_baseline_is_honestly_unavailable():
    statuses = discover_external_baselines()
    assert "baran" in statuses
    assert statuses["baran"].available is False
    assert "unavailable" in statuses["baran"].reason.lower()


def test_backend_research_service_still_loads_file_knowledge(tmp_path):
    service = ResearchRepairService(
        repository=KnowledgeRepository(REPO_ROOT / "testdata" / "knowledge_base"),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: MockLLMAdapter([]),
        store=None,
    )
    from research.models import KnowledgeSpec

    knowledge = service.load_knowledge(KnowledgeSpec(dataset="hospital"))
    assert knowledge.rules
