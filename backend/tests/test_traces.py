import pytest

from research.knowledge import KnowledgeRepository, KnowledgeRetriever
from research.llm import LLMConfigurationError, MockLLMAdapter
from research.models import (
    Cell,
    DecisionTrace,
    KnowledgeSpec,
    ResearchRepairRequest,
    TransformSpec,
)
from research.service import ResearchRepairService
from research.traces import TraceStore


def _service(tmp_path, resolver):
    return ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=resolver,
    )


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
                "validation_source": "development_split",
                "applications": 3,
            }
            if certified
            else {}
        ),
    )
    return rule.model_dump(mode="json")


def test_trace_store_round_trip_and_validation(tmp_path):
    store = TraceStore(tmp_path / "traces")
    trace = DecisionTrace(run_id="run-1", cell_id="c1", strategy="role_aware")
    path = store.write("run-1", [trace])
    assert path.exists()

    traces = store.read("run-1")
    assert len(traces) == 1
    assert traces[0].cell_id == "c1"
    assert traces[0].routing_decision == "review"

    store.write("run-1", [trace])
    assert len(store.read("run-1")) == 2

    assert store.read("missing") == []
    with pytest.raises(ValueError):
        store.read("../escape")


async def test_service_writes_complete_decision_trace(
    tmp_path, make_rule, make_cell
):
    mock = MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    service = _service(tmp_path, lambda profile: mock)
    request = ResearchRepairRequest(
        strategy="role_aware",
        cells=[make_cell(cell_id="c1", value="al")],
        knowledge=KnowledgeSpec(rules=[_rule_dict(make_rule)], cases=[]),
        model_profile="mock",
    )

    response = await service.repair(request)

    assert response.run_id
    assert response.trace_file == f"{response.run_id}.jsonl"
    assert response.results[0].primary == "AL"
    assert response.results[0].routing_decision == "suggest"

    traces = service.trace_store.read(response.run_id)
    assert len(traces) == 1
    trace = traces[0]
    assert trace.run_id == response.run_id
    assert trace.cell_id == "c1"
    assert trace.strategy == "role_aware"
    assert trace.observed_value == "al"
    assert trace.proposed_value == "AL"
    assert trace.retrieved_rule_ids == ["r1"]
    assert trace.retrieved_rules[0]["rule_id"] == "r1"
    assert trace.retrieved_rules[0]["description"] == "State codes are uppercase."
    assert trace.rule_candidates[0]["value"] == "AL"
    assert trace.knowledge_condition == "K1"
    assert trace.verification is not None
    assert trace.verification.rule_support == "demonstrated"
    assert trace.verification.case_support == "absent"
    assert trace.rule_support == "demonstrated"
    assert trace.case_support == "absent"
    assert trace.semantic_risk == "unknown_text"
    assert trace.applicable_rule_ids == ["r1"]
    assert trace.routing_decision == "suggest"
    assert trace.routing_reason == "verified_rule_support"
    assert trace.human_or_oracle_feedback is None
    assert trace.llm_calls == 1
    assert trace.token_usage_available is False
    assert len(trace.llm_call_records) == 1
    assert trace.prompt_version == "research-repair.v1"
    assert trace.llm_call_records[0].prompt_text
    assert "State codes are uppercase." in trace.llm_call_records[0].prompt_text


async def test_service_marks_deterministic_noop_as_unchanged(
    tmp_path, make_rule, make_cell
):
    mock = MockLLMAdapter([])
    service = _service(tmp_path, lambda profile: mock)
    rule = _rule_dict(make_rule)
    rule["output_constraints"] = {"regex": "^[A-Z]+$"}
    request = ResearchRepairRequest(
        strategy="mediation",
        cells=[make_cell(cell_id="c1", value="AL")],
        knowledge=KnowledgeSpec(rules=[rule], cases=[]),
        model_profile="mock",
    )

    response = await service.repair(request)

    result = response.results[0]
    assert result.primary == "AL"
    assert result.routing_decision == "suggest"
    assert result.unchanged is True
    assert mock.prompts == []


async def test_service_echoed_original_under_review_is_not_unchanged(
    tmp_path, make_rule, make_cell
):
    mock = MockLLMAdapter(
        [
            {
                "mode": "aligned",
                "repair": "a1",
                "evidence": ["r1"],
                "justification": "kept the original value",
            }
        ]
    )
    service = _service(tmp_path, lambda profile: mock)
    rule = make_rule(
        "r1",
        "state",
        description="State codes are uppercase.",
        rule_type="textual",
        output_constraints={"regex": "^[A-Z]+$"},
    ).model_dump(mode="json")
    request = ResearchRepairRequest(
        strategy="mediation",
        cells=[make_cell(cell_id="c1", value="a1")],
        knowledge=KnowledgeSpec(rules=[rule], cases=[]),
        model_profile="mock",
    )

    response = await service.repair(request)

    result = response.results[0]
    assert result.primary == "a1"
    assert result.routing_decision == "review"
    assert result.unchanged is False


async def test_service_sequential_fast_path_without_configured_model(    tmp_path, make_rule, make_cell
):
    def resolver(profile):
        raise LLMConfigurationError("no model configured")

    service = _service(tmp_path, resolver)
    request = ResearchRepairRequest(
        strategy="sequential",
        cells=[make_cell(cell_id="c1", value="al")],
        knowledge=KnowledgeSpec(
            rules=[_rule_dict(make_rule, certified=True)], cases=[]
        ),
    )

    response = await service.repair(request)

    assert response.results[0].primary == "AL"
    assert response.results[0].routing_decision == "suggest"
    trace = service.trace_store.read(response.run_id)[0]
    assert trace.llm_calls == 0
    assert trace.model_id is None


async def test_service_role_aware_without_model_fails(tmp_path, make_rule, make_cell):
    def resolver(profile):
        raise LLMConfigurationError("no model configured")

    service = _service(tmp_path, resolver)
    request = ResearchRepairRequest(
        strategy="role_aware",
        cells=[make_cell(cell_id="c1", value="al")],
        knowledge=KnowledgeSpec(rules=[_rule_dict(make_rule)], cases=[]),
    )

    with pytest.raises(LLMConfigurationError):
        await service.repair(request)


async def test_service_writes_one_trace_per_cell(
    tmp_path, make_rule, make_cell
):
    mock = MockLLMAdapter(
        [
            {"repair": "AL", "evidence": ["r1"]},
            {"repair": "AL", "evidence": ["r1"]},
        ]
    )
    service = _service(tmp_path, lambda profile: mock)
    request = ResearchRepairRequest(
        strategy="role_aware",
        cells=[
            make_cell(cell_id="c1", value="al"),
            make_cell(cell_id="c2", value="al"),
        ],
        knowledge=KnowledgeSpec(rules=[_rule_dict(make_rule)], cases=[]),
    )

    response = await service.repair(request)

    traces = service.trace_store.read(response.run_id)
    assert [trace.cell_id for trace in traces] == ["c1", "c2"]
    assert len(response.results) == 2
