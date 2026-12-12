import itertools
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from research.api import create_router
from research.knowledge import KnowledgeRepository, KnowledgeRetriever
from research.llm import MockLLMAdapter
from research.models import Case, ConfirmedValue, ReviewDecision, Rule
from research.service import ResearchRepairService
from research.store import ResearchStore
from research.traces import TraceStore


def _client(service):
    app = FastAPI()
    app.include_router(create_router(service))
    return TestClient(app)


def _service(tmp_path, store):
    return ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: MockLLMAdapter([]),
        store=store,
    )


def _seed_cases(store, count=100, dataset="demo"):
    values = [
        "".join(pair)
        for pair in itertools.islice(
            itertools.product("abcdefghij", "abcdefghij"), count
        )
    ]
    for value in values:
        store.save_case(
            Case(
                case_id=f"state-{value}",
                column="state",
                dirty_value=value,
                corrected_value=value.upper(),
                dataset_scope=dataset,
                validation_source="human",
            )
        )
    return values


def test_clear_store_api_is_dataset_scoped(tmp_path, store):
    store.save_rule(
        Rule(
            rule_id="r1",
            column="state",
            dataset_scope="demo",
            description="Use full state names.",
        )
    )
    store.save_case(
        Case(
            case_id="c1",
            column="state",
            dirty_value="al",
            corrected_value="Alabama",
            dataset_scope="demo",
        )
    )
    store.save_rule(
        Rule(
            rule_id="r2",
            column="state",
            dataset_scope="other",
            description="Keep this rule.",
        )
    )
    client = _client(_service(tmp_path, store))

    response = client.post("/research/store/clear", json={"dataset": "demo"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["deleted"]["rules"] == 1
    assert body["deleted"]["cases"] == 1
    assert client.get("/research/store/rules?dataset=demo").json() == []
    assert [rule["rule_id"] for rule in client.get("/research/store/rules?dataset=other").json()] == ["r2"]
    assert client.get("/research/store/cases?dataset=demo").json() == []


def test_phase2_api_full_discovery_approval_and_feedback(tmp_path, store):
    _seed_cases(store)
    client = _client(_service(tmp_path, store))

    discover = client.post(
        "/research/evolution/discover",
        json={
            "dataset": "demo",
            "use_store": True,
            "thresholds": {
                "min_support": 3,
                "min_distinct_values": 2,
                "min_validation_applications": 3,
                "min_repair_precision": 0.9,
                "require_clean_value_preservation": True,
            },
        },
    )
    assert discover.status_code == 200, discover.text
    body = discover.json()
    assert body["candidates"]
    assert set(body["discovery_case_ids"]).isdisjoint(body["validation_case_ids"])
    candidate = body["candidates"][0]
    assert candidate["validation"]["passed"] is True
    assert candidate["validation"]["held_out_precision"] == 1.0

    listing = client.get("/research/evolution/candidates")
    assert listing.status_code == 200
    assert len(listing.json()) == 1

    approve = client.post(
        f"/research/evolution/candidates/{candidate['candidate_id']}/approve",
        json={"actor": "alice", "reason": "validated"},
    )
    assert approve.status_code == 200, approve.text
    approval = approve.json()
    assert approval["rule"]["status"] == "active"
    assert approval["covered_case_ids"]
    rule_id = approval["rule"]["rule_id"]

    rules = client.get("/research/store/rules", params={"status": "active"})
    assert rules.status_code == 200
    assert [item["rule_id"] for item in rules.json()] == [rule_id]

    cases = client.get("/research/store/cases", params={"include_covered": False})
    assert cases.status_code == 200
    assert cases.json() == []

    stats = client.get("/research/store/stats")
    assert stats.status_code == 200
    assert stats.json()["rules_active"] == 1
    assert stats.json()["candidates_promoted"] == 1

    feedback = client.post(
        "/research/feedback",
        json={
            "cell_id": "new-cell",
            "dataset": "demo",
            "column": "state",
            "dirty_value": "zz",
            "proposed_value": "ZZ",
            "decision": "accept",
            "reviewer": "alice",
        },
    )
    assert feedback.status_code == 200, feedback.text
    assert feedback.json()["case"]["corrected_value"] == "ZZ"
    assert feedback.json()["counterexample_rule_ids"] == []

    reviews = client.get("/research/reviews")
    assert reviews.status_code == 200
    assert len(reviews.json()) == 1
    assert reviews.json()[0]["status"] == "accepted"

    audit = client.get(
        "/research/store/audit", params={"entity_type": "rule", "entity_id": rule_id}
    )
    assert audit.status_code == 200
    assert any(event["action"] == "promote" for event in audit.json())


def test_phase2_api_lifecycle_and_review_filters(tmp_path, store):
    _seed_cases(store, count=60)
    client = _client(_service(tmp_path, store))
    discover = client.post(
        "/research/evolution/discover",
        json={"dataset": "demo", "use_store": True},
    )
    candidate = discover.json()["candidates"][0]
    approve = client.post(
        f"/research/evolution/candidates/{candidate['candidate_id']}/approve",
        json={"actor": "alice"},
    )
    rule_id = approve.json()["rule"]["rule_id"]

    disabled = client.post(
        f"/research/store/rules/{rule_id}/disable",
        json={"actor": "alice", "reason": "manual"},
    )
    assert disabled.status_code == 200
    assert disabled.json()["status"] == "disabled"

    revoked = client.post(
        f"/research/store/rules/{rule_id}/revoke",
        json={"actor": "alice", "reason": "unsafe"},
    )
    assert revoked.status_code == 200
    assert revoked.json()["status"] == "revoked"

    reactivate = client.post(
        f"/research/store/rules/{rule_id}/activate",
        json={"actor": "alice"},
    )
    assert reactivate.status_code == 400

    store.save_review(
        ReviewDecision(
            decision_id="review-constraint",
            cell_id="c1",
            column="state",
            status="pending",
            violations=["constraint_failed:r1:allowed_values"],
        )
    )
    store.save_review(
        ReviewDecision(
            decision_id="review-deferred",
            cell_id="c2",
            column="state",
            status="deferred",
        )
    )
    constraints = client.get(
        "/research/reviews", params={"issue": "constraint_violation"}
    )
    assert constraints.status_code == 200
    assert [item["decision_id"] for item in constraints.json()] == [
        "review-constraint"
    ]
    deferred = client.get("/research/reviews", params={"issue": "deferred"})
    assert [item["decision_id"] for item in deferred.json()] == [
        "review-deferred"
    ]


def test_phase2_api_store_unavailable(tmp_path):
    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: MockLLMAdapter([]),
        store=None,
    )
    client = _client(service)
    assert client.get("/research/store/stats").status_code == 503
    assert (
        client.post(
            "/research/evolution/discover",
            json={"dataset": "demo", "use_store": True},
        ).status_code
        == 503
    )


def test_phase2_api_discovery_requires_cases_when_store_disabled(tmp_path, store):
    client = _client(_service(tmp_path, store))
    response = client.post(
        "/research/evolution/discover",
        json={"dataset": "demo", "use_store": False},
    )
    assert response.status_code == 400


def test_phase2_api_unverified_candidate_cannot_be_approved(tmp_path, store):
    _seed_cases(store, count=20)
    client = _client(_service(tmp_path, store))
    discover = client.post(
        "/research/evolution/discover",
        json={
            "dataset": "demo",
            "use_store": True,
            "thresholds": {"min_validation_applications": 1000},
        },
    )
    assert discover.status_code == 200
    candidate = discover.json()["candidates"][0]
    assert candidate["validation"]["passed"] is False
    approve = client.post(
        f"/research/evolution/candidates/{candidate['candidate_id']}/approve",
        json={"actor": "alice"},
    )
    assert approve.status_code == 400


def test_phase2_api_feedback_persists_instruction_and_context(tmp_path, store):
    client = _client(_service(tmp_path, store))
    response = client.post(
        "/research/feedback",
        json={
            "run_id": "run-1",
            "cell_id": "cell-1",
            "dataset": "demo",
            "column": "state",
            "dirty_value": "al",
            "row_context": {"country_code": "US"},
            "instruction": "Use full state names.",
            "proposed_value": "Alabama",
            "decision": "accept",
            "reviewer": "alice",
        },
    )
    assert response.status_code == 200, response.text
    case = response.json()["case"]
    assert case["row_context"] == {"country_code": "US"}
    assert case["metadata"]["instruction"] == "Use full state names."


def test_phase2_api_llm_drafts_textual_rules_and_approves(tmp_path, store):
    _seed_cases(store, count=12, dataset="demo")
    mock = MockLLMAdapter(
        [
            {"rules": ["State codes are written as upper-case values."]},
        ]
    )
    profiles = []

    def resolver(profile):
        profiles.append(profile)
        return mock

    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=resolver,
        store=store,
    )
    client = _client(service)
    response = client.post(
        "/research/evolution/draft",
        json={
            "dataset": "demo",
            "source": "corrections",
            "model_profile": "local_small",
            "max_rules_per_column": 3,
            "actor": "alice",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert profiles == ["local_small"]
    assert body["model_id"] == mock.model_id
    assert len(body["candidates"]) == 1
    candidate = body["candidates"][0]
    assert candidate["proposed_rule"]["rule_type"] == "textual"
    assert candidate["proposed_rule"]["status"] == "candidate"
    assert candidate["validation"] is None
    assert candidate["checks"]["consistency"]["status"] == "unverified"
    assert candidate["checks"]["preservation"]["status"] == "unverified"
    assert len(candidate["support_case_ids"]) == 12

    approve = client.post(
        f"/research/evolution/candidates/{candidate['candidate_id']}/approve",
        json={"actor": "alice", "reason": "reviewed draft"},
    )
    assert approve.status_code == 200, approve.text
    approval = approve.json()
    assert approval["rule"]["status"] == "active"
    assert approval["rule"]["rule_type"] == "textual"
    assert approval["rule"]["certification"]["certified"] is False
    assert approval["rule"]["certification"]["validation_source"] == "llm_promoted"

    active = client.get(
        "/research/store/rules", params={"dataset": "demo", "status": "active"}
    )
    assert active.status_code == 200
    assert [item["description"] for item in active.json()] == [
        "State codes are written as upper-case values."
    ]


def test_phase2_api_draft_filters_to_requested_column(tmp_path, store):
    _seed_cases(store, count=12, dataset="demo")  # state cases
    store.save_case(
        Case(
            case_id="city-1",
            column="city",
            dirty_value="nyc",
            corrected_value="New York",
            dataset_scope="demo",
            validation_source="human",
        )
    )
    mock = MockLLMAdapter([{"rules": ["City names are full."]}])
    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: mock,
        store=store,
    )
    client = _client(service)

    response = client.post(
        "/research/evolution/draft",
        json={
            "dataset": "demo",
            "column": "city",
            "source": "corrections",
            "model_profile": "local_small",
            "max_rules_per_column": 1,
            "run_checks": False,
            "actor": "alice",
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["candidates"]) == 1
    candidate = body["candidates"][0]
    assert candidate["proposed_rule"]["column"] == "city"
    assert candidate["support_case_ids"] == ["city-1"]


def test_phase2_api_candidate_checks_edit_defer_and_approve(tmp_path, store):
    _seed_cases(store, count=12, dataset="demo")
    store.save_confirmed_value(
        ConfirmedValue(
            confirmation_id="conf-1",
            column="state",
            value="AA",
            dataset_scope="demo",
            cell_id="cell-1",
        )
    )
    batches = [
        [
            {
                "rules": [
                    {
                        "text": "State codes use upper case.",
                        "applicability": "state column",
                        "exceptions": [],
                        "supporting_ids": ["state-aa"],
                    }
                ]
            },
            {
                "status": "pass",
                "counterexample_ids": [],
                "conflicting_rule_ids": [],
                "reason": "no contradiction",
            },
            {
                "status": "fail",
                "changed_value_ids": ["conf-1"],
                "reason": "would change a confirmed value",
            },
        ],
        [
            {
                "status": "pass",
                "counterexample_ids": [],
                "conflicting_rule_ids": [],
                "reason": "no contradiction after edit",
            },
            {
                "status": "pass",
                "changed_value_ids": [],
                "reason": "no confirmed value changed",
            },
        ],
    ]

    def resolver(profile):
        return MockLLMAdapter(batches.pop(0))

    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=resolver,
        store=store,
    )
    client = _client(service)
    draft = client.post(
        "/research/evolution/draft",
        json={
            "dataset": "demo",
            "source": "corrections",
            "model_profile": "local_small",
            "max_rules_per_column": 5,
            "run_checks": True,
            "actor": "alice",
        },
    )
    assert draft.status_code == 200, draft.text
    candidate = draft.json()["candidates"][0]
    assert candidate["proposed_rule"]["applicability_text"] == "state column"
    assert candidate["support_case_ids"] == ["state-aa"]
    assert candidate["checks"]["consistency"]["status"] == "pass"
    assert candidate["checks"]["preservation"]["status"] == "fail"

    blocked = client.post(
        f"/research/evolution/candidates/{candidate['candidate_id']}/approve",
        json={"actor": "alice", "reason": "trying without override"},
    )
    assert blocked.status_code == 400

    edited = client.post(
        f"/research/evolution/candidates/{candidate['candidate_id']}/edit",
        json={
            "actor": "alice",
            "description": "State values are upper-case two-letter codes.",
            "applicability_text": "state column",
            "exceptions": ["historical values"],
            "model_profile": "local_small",
        },
    )
    assert edited.status_code == 200, edited.text
    assert edited.json()["checks"]["preservation"]["status"] == "pass"
    assert edited.json()["proposed_rule"]["exceptions"] == ["historical values"]

    deferred = client.post(
        f"/research/evolution/candidates/{candidate['candidate_id']}/defer",
        json={"actor": "alice", "reason": "awaiting review"},
    )
    assert deferred.status_code == 200
    assert deferred.json()["status"] == "deferred"

    approve = client.post(
        f"/research/evolution/candidates/{candidate['candidate_id']}/approve",
        json={"actor": "alice", "reason": "reviewed"},
    )
    assert approve.status_code == 200, approve.text
    rule = approve.json()["rule"]
    assert rule["status"] == "active"
    assert rule["certification"]["certified"] is False
    assert rule["check_results"]["preservation"]["status"] == "pass"
    assert rule["support_case_ids"] == ["state-aa"]


def test_phase2_api_clean_sample_drafting(tmp_path, store):
    mock = MockLLMAdapter(
        [
            {
                "rules": [
                    {
                        "text": "Road names use expanded street types.",
                        "applicability": "road column",
                        "exceptions": [],
                        "supporting_ids": ["S1"],
                    }
                ]
            }
        ]
    )
    service = ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: mock,
        store=store,
    )
    client = _client(service)
    response = client.post(
        "/research/evolution/draft-clean",
        data={
            "dataset": "demo",
            "model_profile": "local_small",
            "max_rules_per_column": "5",
            "max_rows": "100",
            "run_checks": "true",
            "actor": "alice",
        },
        files={
            "file": (
                "clean.csv",
                b"road,region\nMain Ave,MA\nOak St,CA\n",
                "text/csv",
            )
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "clean_sample"
    assert len(body["candidates"]) == 1
    candidate = body["candidates"][0]
    assert candidate["proposed_rule"]["origin"] == "clean_sample"
    assert candidate["checks"]["consistency"]["status"] == "unverified"
    assert candidate["checks"]["preservation"]["status"] == "unverified"


def test_phase2_api_import_simple_files_and_export(tmp_path, store):
    client = _client(_service(tmp_path, store))
    rules_payload = [
        {
            "id": "R1",
            "attr": "road",
            "text": "Street types and directions are written in full.",
        }
    ]
    cases_payload = [
        {
            "id": "C1",
            "attr": "road",
            "dirty": "Groveland Ave",
            "clean": "Groveland Avenue",
            "context": {"locality": "Chicago", "region": "Illinois"},
        }
    ]
    response = client.post(
        "/research/store/import-files/demo",
        files={
            "rules_file": (
                "kb_demo.json",
                json.dumps(rules_payload).encode("utf-8"),
                "application/json",
            ),
            "cases_file": (
                "cl_demo.json",
                json.dumps(cases_payload).encode("utf-8"),
                "application/json",
            ),
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["rules"] == 1
    assert response.json()["cases"] == 1

    rules = client.get("/research/store/rules", params={"dataset": "demo"})
    assert rules.status_code == 200
    stored_rule = rules.json()[0]
    assert stored_rule["rule_id"] == "R1"
    assert stored_rule["column"] == "road"
    assert stored_rule["description"].startswith("Street types")
    assert stored_rule["dataset_scope"] == "demo"

    cases = client.get("/research/store/cases", params={"dataset": "demo"})
    assert cases.status_code == 200
    stored_case = cases.json()[0]
    assert stored_case["case_id"] == "C1"
    assert stored_case["corrected_value"] == "Groveland Avenue"
    assert stored_case["row_context"]["locality"] == "Chicago"

    exported_rules = client.get(
        "/research/store/export/rules", params={"dataset": "demo"}
    )
    assert exported_rules.status_code == 200
    assert exported_rules.json() == [
        {
            "id": "R1",
            "attr": "road",
            "text": "Street types and directions are written in full.",
        }
    ]
    exported_cases = client.get(
        "/research/store/export/cases", params={"dataset": "demo"}
    )
    assert exported_cases.status_code == 200
    assert exported_cases.json() == [
        {
            "id": "C1",
            "attr": "road",
            "dirty": "Groveland Ave",
            "clean": "Groveland Avenue",
            "context": {"locality": "Chicago", "region": "Illinois"},
        }
    ]

    missing = client.post("/research/store/import-files/demo")
    assert missing.status_code == 400


def test_phase2_api_manual_rule_and_case_creation(tmp_path, store):
    client = _client(_service(tmp_path, store))

    rule_response = client.post(
        "/research/store/rules",
        json={
            "dataset": "demo",
            "column": "state",
            "description": "Two-letter state codes are uppercase.",
        },
    )
    assert rule_response.status_code == 200, rule_response.text
    rule = rule_response.json()
    assert rule["rule_type"] == "textual"
    assert rule["status"] == "active"
    assert rule["dataset_scope"] == "demo"
    assert rule["description"].startswith("Two-letter")

    rules = client.get("/research/store/rules", params={"dataset": "demo"})
    assert [item["rule_id"] for item in rules.json()] == [rule["rule_id"]]

    case_response = client.post(
        "/research/store/cases",
        json={
            "dataset": "demo",
            "column": "state",
            "dirty_value": "al",
            "corrected_value": "AL",
        },
    )
    assert case_response.status_code == 200, case_response.text
    case = case_response.json()
    assert case["validation_source"] == "human"
    assert case["dataset_scope"] == "demo"
    assert case["dirty_value"] == "al"

    cases = client.get("/research/store/cases", params={"dataset": "demo"})
    assert [item["case_id"] for item in cases.json()] == [case["case_id"]]

    missing_description = client.post(
        "/research/store/rules",
        json={"dataset": "demo", "column": "state"},
    )
    assert missing_description.status_code == 400
    missing_transform = client.post(
        "/research/store/rules",
        json={
            "dataset": "demo",
            "column": "state",
            "rule_type": "executable",
        },
    )
    assert missing_transform.status_code == 400
