from pathlib import Path

import pytest

from research.experiments.datasets import (
    DatasetUnavailable,
    default_dataset_specs,
    load_benchmark_dataset,
)
from research.knowledge import KnowledgeBase, KnowledgeRepository, KnowledgeRetriever
from research.llm import MockLLMAdapter
from research.models import Cell
from research.rule_engine import adapt_case, execute_rules
from research.strategies import MediationStrategy

REPO_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_ROOT = REPO_ROOT / "testdata" / "knowledge_base"


def test_address_table_slice_loads_and_pairs():
    specs = default_dataset_specs(REPO_ROOT)
    try:
        dataset = load_benchmark_dataset(specs["addresstable"], base_dir=REPO_ROOT)
    except DatasetUnavailable as exc:
        pytest.skip(str(exc))
    assert dataset.row_count == 99
    assert dataset.cells
    assert {"road", "postcode", "region"}.issubset(set(dataset.paired_columns))
    cells_by_column = {cell.column for cell in dataset.cells}
    assert {"road", "postcode", "region"}.issubset(cells_by_column)
    sample = next(cell for cell in dataset.cells if cell.column == "road")
    assert "country_code" in sample.context or "locality" in sample.context


def test_address_table_rules_and_case_transfer():
    repository = KnowledgeRepository(KNOWLEDGE_ROOT)
    rules, _ = repository.load_rules("addresstable")
    cases, _ = repository.load_cases("addresstable")
    assert len(rules) == 4
    assert len(cases) == 16

    by_id = {rule.rule_id: rule for rule in rules}
    postcode_rule = by_id["addresstable-postcode-rule"]
    state_rule = by_id["addresstable-state-rule"]
    assert execute_rules([postcode_rule], "4011", {}, column="postcode", dataset="addresstable").value == "04011"
    assert execute_rules([state_rule], "TX", {}, column="region", dataset="addresstable").value == "Texas"
    assert by_id["addresstable-road-rule"].transformation is None

    hennepin = next(
        case for case in cases
        if case.dirty_value == "Hennepin Ave South" and case.corrected_value == "Hennepin Avenue South"
    )
    adapted = adapt_case(hennepin, "Dorchester Ave")
    assert adapted is not None
    assert adapted.value == "Dorchester Avenue"


async def test_address_table_compliant_road_value_is_unchanged():
    repository = KnowledgeRepository(KNOWLEDGE_ROOT)
    rules, _ = repository.load_rules("addresstable")
    cases, _ = repository.load_cases("addresstable")
    cell = Cell(
        cell_id="row-0:road",
        column="road",
        value="Firewheel Drive",
        dataset="addresstable",
    )
    knowledge = KnowledgeRetriever().retrieve(
        KnowledgeBase(rules=rules, cases=cases), cell
    )
    mock = MockLLMAdapter([])

    outcome = await MediationStrategy().process(cell, knowledge, mock)

    assert outcome.primary == "Firewheel Drive"
    assert outcome.routing_decision == "suggest"
    assert outcome.decision_reason == "already_valid"
    assert outcome.llm_skipped is True
    assert mock.prompts == []
