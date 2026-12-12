from pathlib import Path

import pytest

from research.knowledge import (
    KnowledgeError,
    KnowledgeRepository,
    KnowledgeRetriever,
    case_from_row,
    rule_from_row,
)
from research.models import Cell, TransformSpec
from research.rule_engine import execute_rules

REPO_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_ROOT = REPO_ROOT / "testdata" / "knowledge_base"


def test_legacy_conference_files_load():
    repository = KnowledgeRepository(KNOWLEDGE_ROOT)
    knowledge = repository.load("hospital")

    assert len(knowledge.rules) == 3
    assert len(knowledge.cases) == 10
    assert set(knowledge.source_files) == {"rules", "cases"}

    rule = next(item for item in knowledge.rules if item.rule_id == "1")
    assert rule.column == "State"
    assert rule.dataset_scope == "hospital"
    assert rule.description == "State codes must be two uppercase letters."
    assert rule.rule_type == "textual"
    assert rule.transformation is None
    assert rule.status == "active"

    case = next(item for item in knowledge.cases if item.case_id == "1")
    assert case.column == "state"
    assert case.dirty_value == "al"
    assert case.corrected_value == "AL"
    assert case.dataset_scope == "hospital"
    assert case.validation_source == "human"
    assert case.metadata.get("legacy_conference_row") is True


def test_beers_alias_loads_beer_files():
    repository = KnowledgeRepository(KNOWLEDGE_ROOT)
    rules, rules_path = repository.load_rules("beers")
    cases, cases_path = repository.load_cases("beers")
    assert rules_path.name == "domain_kb_beer.jsonl"
    assert cases_path.name == "history_log_beer.jsonl"
    assert rules and cases
    assert rules[0].dataset_scope == "beer"
    assert {case.dataset_scope for case in cases} == {"beer"}


def test_legacy_retrieval_is_column_aware():
    repository = KnowledgeRepository(KNOWLEDGE_ROOT)
    knowledge = repository.load("hospital")
    retrieved = KnowledgeRetriever().retrieve(
        knowledge,
        Cell(
            cell_id="c1",
            column="state",
            value="al",
            dataset="hospital",
            context={},
        ),
        top_k_rules=5,
        top_k_cases=5,
    )
    assert [item.rule.rule_id for item in retrieved.rules] == ["1"]
    assert {item.case.case_id for item in retrieved.cases} == {"1", "2"}
    assert all(item.context_status == "in_context" for item in retrieved.cases)


def test_legacy_rows_map_to_extended_schema():
    rule = rule_from_row(
        {
            "id": "7",
            "table": "hospital",
            "column": "PhoneNumber",
            "domain_rule": "Phone numbers must follow XXX-XXX-XXXX.",
        }
    )
    assert rule.rule_id == "7"
    assert rule.dataset_scope == "hospital"
    assert rule.origin == "clean_sample"
    assert rule.rule_type == "textual"

    case = case_from_row(
        {
            "id": "9",
            "table": "hospital",
            "column": "phonenumber",
            "dirty_value": "2053258100",
            "clean_value": "205-325-8100",
            "timestamp": "2025-09-16T09:10:05Z",
        }
    )
    assert case.case_id == "9"
    assert case.corrected_value == "205-325-8100"
    assert case.created_at.year == 2025
    assert case.validation_source == "human"


def test_simple_rule_and_case_rows_map_to_models():
    rule = rule_from_row(
        {
            "id": "R1",
            "attr": "road",
            "text": "Street types and directions are written in full.",
        }
    )
    assert rule.rule_id == "R1"
    assert rule.column == "road"
    assert rule.description.startswith("Street types")
    assert rule.rule_type == "textual"
    assert rule.status == "active"

    case = case_from_row(
        {
            "id": "C1",
            "attr": "road",
            "dirty": "Groveland Ave",
            "clean": "Groveland Avenue",
            "context": {"locality": "Chicago", "region": "Illinois"},
        }
    )
    assert case.case_id == "C1"
    assert case.column == "road"
    assert case.dirty_value == "Groveland Ave"
    assert case.corrected_value == "Groveland Avenue"
    assert case.row_context["locality"] == "Chicago"


def test_cl_cell_row_maps_cell_id_and_provenance():
    case = case_from_row(
        {
            "cell_id": "1892:road",
            "row": 1892,
            "attr": "road",
            "dirty": "",
            "clean": "41st Street South",
            "partition": "knowledge",
            "context": {"locality": "Birmingham", "region": "AL"},
        }
    )
    assert case.case_id == "1892:road"
    assert case.corrected_value == "41st Street South"
    assert case.metadata["row"] == 1892
    assert case.metadata["partition"] == "knowledge"


def test_repository_loads_simple_kb_and_cl_files(tmp_path):
    import json

    (tmp_path / "kb_demo.json").write_text(
        json.dumps(
            [
                {
                    "id": "R1",
                    "attr": "road",
                    "text": "Street types are written in full.",
                }
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "cl_demo.json").write_text(
        json.dumps(
            [
                {
                    "id": "C1",
                    "attr": "road",
                    "dirty": "Groveland Ave",
                    "clean": "Groveland Avenue",
                    "context": {"locality": "Chicago"},
                }
            ]
        ),
        encoding="utf-8",
    )
    repository = KnowledgeRepository(tmp_path)
    rules, rules_path = repository.load_rules("demo")
    cases, cases_path = repository.load_cases("demo")
    assert rules_path.name == "kb_demo.json"
    assert cases_path.name == "cl_demo.json"
    assert rules[0].dataset_scope == "demo"
    assert cases[0].dataset_scope == "demo"
    assert rules[0].column == "road"
    assert cases[0].corrected_value == "Groveland Avenue"


def test_extended_rule_row_loads_executable_rule():
    rule = rule_from_row(
        {
            "rule_id": "abv-1",
            "column": "abv",
            "dataset_scope": "beers",
            "description": "ABV is stored as a fraction.",
            "rule_type": "executable",
            "transformation": {
                "kind": "numeric_transformation",
                "params": {
                    "scale": 0.01,
                    "decimals": 3,
                    "input_unit": "%",
                    "output_unit": "",
                },
            },
            "output_constraints": {"min_value": 0, "max_value": 1},
            "origin": "correction",
            "status": "active",
            "certification": {
                "certified": True,
                "clean_value_preservation": True,
            },
        }
    )
    assert rule.transformation == TransformSpec(
        kind="numeric_transformation",
        params={
            "scale": 0.01,
            "decimals": 3,
            "input_unit": "%",
            "output_unit": "",
        },
    )
    assert rule.output_constraints is not None
    assert rule.certification["certified"] is True

    execution = execute_rules([rule], "5.5%", {}, column="abv", dataset="beers")
    assert execution.status == "applied"
    assert execution.value == "0.055"


def test_repository_rejects_path_escape():
    repository = KnowledgeRepository(KNOWLEDGE_ROOT)
    with pytest.raises(KnowledgeError):
        repository.load_rules(path="../../etc/passwd")
    with pytest.raises(KnowledgeError):
        repository.load_rules(dataset="../hospital")


def test_repository_reports_missing_files():
    repository = KnowledgeRepository(KNOWLEDGE_ROOT)
    with pytest.raises(KnowledgeError):
        repository.load("does_not_exist")


async def test_legacy_hospital_repair_end_to_end(tmp_path):
    from research.llm import MockLLMAdapter
    from research.models import KnowledgeSpec, ResearchRepairRequest
    from research.service import ResearchRepairService
    from research.traces import TraceStore

    service = ResearchRepairService(
        repository=KnowledgeRepository(KNOWLEDGE_ROOT),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: MockLLMAdapter(
            [{"repair": "AL", "evidence": ["1"]}]
        ),
    )
    request = ResearchRepairRequest(
        strategy="role_aware",
        cells=[
            Cell(
                cell_id="c1",
                column="state",
                value="al",
                dataset="hospital",
            )
        ],
        knowledge=KnowledgeSpec(dataset="hospital"),
    )

    response = await service.repair(request)

    assert response.results[0].primary == "AL"
    assert response.results[0].routing_decision == "suggest"
    trace = service.trace_store.read(response.run_id)[0]
    assert trace.knowledge_condition == "K2"
    assert "1" in trace.retrieved_case_ids
    assert trace.retrieved_cases[0]["case_id"] == "1"
    assert trace.retrieved_cases[0]["dirty_value"] == "al"
    assert trace.retrieved_cases[0]["corrected_value"] == "AL"
    assert trace.verification is not None
    assert trace.verification.case_support == "demonstrated"
