import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from research.api import create_router
from research.knowledge import KnowledgeRepository, KnowledgeRetriever
from research.llm import LLMConfigurationError, MockLLMAdapter
from research.models import TransformSpec
from research.service import ResearchRepairService
from research.store import ResearchStore
from research.traces import TraceStore


@pytest.fixture
def api_service(tmp_path):
    def _make(mock):
        return ResearchRepairService(
            repository=KnowledgeRepository(tmp_path),
            retriever=KnowledgeRetriever(),
            trace_store=TraceStore(tmp_path / "traces"),
            adapter_resolver=lambda profile: mock,
        )

    return _make


def _client(service):
    app = FastAPI()
    app.include_router(create_router(service))
    return TestClient(app)


def _rule_dict(make_rule, certified=False):
    rule = make_rule(
        "r1",
        "state",
        description="State codes are uppercase.",
        rule_type="executable",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "upper"}),
        certification=(
            {
                "certified": True,
                "clean_value_preservation": True,
                "repair_precision": 0.97,
            }
            if certified
            else {}
        ),
    )
    return rule.model_dump(mode="json")


def test_api_repair_returns_result_and_trace(api_service, make_rule):
    mock = MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    client = _client(api_service(mock))

    response = client.post(
        "/research/repair",
        json={
            "strategy": "role_aware",
            "cells": [{"cell_id": "c1", "column": "state", "value": "al"}],
            "knowledge": {"rules": [_rule_dict(make_rule)], "cases": []},
            "model_profile": "mock",
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy"] == "role_aware"
    assert body["results"][0]["primary"] == "AL"
    assert body["results"][0]["routing_decision"] == "suggest"
    assert body["results"][0]["trace"]["knowledge_condition"] == "K1"
    assert body["trace_file"] == f"{body['run_id']}.jsonl"

    trace_response = client.get(f"/research/traces/{body['run_id']}")
    assert trace_response.status_code == 200
    assert len(trace_response.json()["traces"]) == 1


def test_api_lists_strategies(api_service):
    client = _client(api_service(MockLLMAdapter([])))
    response = client.get("/research/strategies")
    assert response.status_code == 200
    strategies = response.json()
    assert {item["name"] for item in strategies} == {
        "mediation",
        "sequential",
        "parallel",
        "evidence_parallel",
        "role_aware",
    }
    default = [item for item in strategies if item["is_default"]]
    assert default and default[0]["name"] == "mediation"


def test_api_execute_rule_chain(api_service, make_rule):
    client = _client(api_service(MockLLMAdapter([])))
    response = client.post(
        "/research/rules/execute",
        json={
            "rules": [_rule_dict(make_rule)],
            "value": "al",
            "column": "state",
        },
    )
    assert response.status_code == 200, response.text
    execution = response.json()["execution"]
    assert execution["status"] == "applied"
    assert execution["value"] == "AL"
    assert execution["applied_rule_ids"] == ["r1"]


def test_api_verify_candidate(api_service, make_rule):
    client = _client(api_service(MockLLMAdapter([])))
    response = client.post(
        "/research/verify",
        json={
            "cell": {"cell_id": "c1", "column": "state", "value": "al"},
            "candidate": "AL",
            "rules": [_rule_dict(make_rule)],
            "evidence_ids": ["r1"],
        },
    )
    assert response.status_code == 200, response.text
    profile = response.json()["verification"]
    assert profile["rule_support"] == "demonstrated"
    assert profile["scope_check"] == "pass"
    assert profile["violations"] == []


def test_api_missing_knowledge_is_400(api_service):
    client = _client(api_service(MockLLMAdapter([])))
    response = client.post(
        "/research/repair",
        json={
            "strategy": "role_aware",
            "cells": [{"cell_id": "c1", "column": "state", "value": "al"}],
            "knowledge": {},
        },
    )
    assert response.status_code == 400


def test_api_empty_cells_is_400(api_service, make_rule):
    client = _client(api_service(MockLLMAdapter([])))
    response = client.post(
        "/research/repair",
        json={
            "strategy": "role_aware",
            "cells": [],
            "knowledge": {"rules": [_rule_dict(make_rule)], "cases": []},
        },
    )
    assert response.status_code == 400


def test_api_model_configuration_is_503(tmp_path, make_rule):
    def resolver(profile):
        raise LLMConfigurationError("no model configured")

    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=resolver,
    )
    client = _client(service)
    response = client.post(
        "/research/repair",
        json={
            "strategy": "role_aware",
            "cells": [{"cell_id": "c1", "column": "state", "value": "al"}],
            "knowledge": {"rules": [_rule_dict(make_rule)], "cases": []},
        },
    )
    assert response.status_code == 503


def test_api_import_bundled_knowledge_and_datasets(tmp_path, make_rule, make_case):
    rule = make_rule("r1", "state", dataset_scope="demo", description="uppercase")
    case = make_case("c1", "state", "al", "AL", dataset_scope="demo")
    (tmp_path / "domain_kb_demo.jsonl").write_text(
        json.dumps(rule.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    (tmp_path / "history_log_demo.jsonl").write_text(
        json.dumps(case.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: MockLLMAdapter([]),
        store=ResearchStore(tmp_path / "research.db"),
    )
    client = _client(service)

    datasets = client.get("/research/store/datasets")
    assert datasets.status_code == 200, datasets.text
    assert datasets.json()["bundled"] == ["demo"]
    assert datasets.json()["stored"] == []

    imported = client.post("/research/store/import/demo")
    assert imported.status_code == 200, imported.text
    assert imported.json()["rules"] == 1
    assert imported.json()["cases"] == 1

    datasets = client.get("/research/store/datasets")
    assert datasets.json()["stored"] == ["demo"]
    assert len(client.get("/research/store/rules").json()) == 1
    assert len(client.get("/research/store/cases").json()) == 1

    missing = client.post("/research/store/import/nope")
    assert missing.status_code == 404

    missing_trace = client.get("/research/traces/does-not-exist")
    assert missing_trace.status_code == 404


def test_api_bootstrap_from_clean_csv(tmp_path):
    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: MockLLMAdapter([]),
        store=ResearchStore(tmp_path / "research.db"),
    )
    client = _client(service)
    csv_bytes = (
        "state,zip\n"
        "AL,01907\nAK,02134\nAZ,85001\nCA,90001\nCO,80201\n"
    ).encode("utf-8")
    response = client.post(
        "/research/store/bootstrap/demo",
        files={"file": ("clean.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["rules"] > 0
    rules = client.get("/research/store/rules", params={"dataset": "demo"}).json()
    assert rules
    assert {rule["origin"] for rule in rules} == {"clean_sample"}
    assert any(rule["transformation"] and rule["transformation"]["kind"] == "case_normalization" for rule in rules)


def test_api_repair_with_file_backed_dataset(tmp_path, make_rule, make_case):
    rule_data = _rule_dict(make_rule)
    rule_data["dataset_scope"] = "demo"
    case_data = make_case("c1", "state", "al", "AL").model_dump(mode="json")
    case_data["dataset_scope"] = "demo"
    (tmp_path / "domain_kb_demo.jsonl").write_text(
        json.dumps(rule_data) + "\n", encoding="utf-8"
    )
    (tmp_path / "history_log_demo.jsonl").write_text(
        json.dumps(case_data) + "\n", encoding="utf-8"
    )

    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: MockLLMAdapter(
            [{"repair": "AL", "evidence": ["r1"]}]
        ),
    )
    client = _client(service)
    response = client.post(
        "/research/repair",
        json={
            "strategy": "role_aware",
            "cells": [
                {
                    "cell_id": "c1",
                    "column": "state",
                    "value": "al",
                    "dataset": "demo",
                }
            ],
            "knowledge": {"dataset": "demo"},
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["results"][0]["primary"] == "AL"
