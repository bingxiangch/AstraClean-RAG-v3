import pytest

from research.llm import LLMConfigurationError, LLMError, MockLLMAdapter
from research.models import OutputConstraints, TransformSpec
from research.strategies import (
    ParallelStrategy,
    RoleAwareStrategy,
    SequentialStrategy,
    compute_candidate_set,
)


def _upper_rule(make_rule, *, certified: bool = False, constraints=None):
    certification = (
        {
            "certified": True,
            "clean_value_preservation": True,
            "repair_precision": 0.97,
            "validation_source": "development_split",
            "applications": 3,
        }
        if certified
        else {}
    )
    return make_rule(
        "r1",
        "state",
        description="State codes are uppercase.",
        rule_type="executable",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "upper"}),
        output_constraints=constraints,
        certification=certification,
    )


def _exact_case(make_case, corrected="AK"):
    return make_case("c1", "state", "al", corrected)


async def test_sequential_certified_fast_path_skips_llm(
    make_rule, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule, certified=True)
    kb = make_kb(rules=[rule])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)
    mock = MockLLMAdapter([])

    outcome = await SequentialStrategy().process(cell, knowledge, mock)

    assert outcome.routing_decision == "suggest"
    assert outcome.primary == "AL"
    assert outcome.llm_skipped is True
    assert outcome.llm_calls == []
    assert outcome.decision_reason == "certified_rule_fast_path"
    assert mock.prompts == []


async def test_sequential_uncertified_rule_uses_llm(
    make_rule, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule, certified=False)
    kb = make_kb(rules=[rule])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)
    mock = MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])

    outcome = await SequentialStrategy().process(cell, knowledge, mock)

    assert outcome.routing_decision == "suggest"
    assert outcome.primary == "AL"
    assert outcome.llm_skipped is False
    assert len(outcome.llm_calls) == 1
    assert len(mock.prompts) == 1
    assert "Rules that apply" in mock.prompts[0]


async def test_sequential_without_model_routes_to_review(
    make_rule, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule, certified=False)
    kb = make_kb(rules=[rule])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)

    outcome = await SequentialStrategy().process(cell, knowledge, None)

    assert outcome.routing_decision == "review"
    assert outcome.primary is None
    assert outcome.alternatives == ["AL"]
    assert outcome.error and "not configured" in outcome.error


async def test_sequential_conflicts_are_not_suggested(
    make_rule, make_cell, make_kb, retriever
):
    upper = _upper_rule(make_rule)
    lower = make_rule(
        "r2",
        "state",
        rule_type="executable",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "lower"}),
    )
    kb = make_kb(rules=[upper, lower])
    cell = make_cell(value="Al")
    knowledge = retriever.retrieve(kb, cell)
    mock = MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])

    outcome = await SequentialStrategy().process(cell, knowledge, mock)

    assert outcome.routing_decision == "review"
    assert outcome.rule_execution.status == "conflict"
    assert any(
        violation.startswith("conflicting_rules") for violation in outcome.verification.violations
    )


async def test_parallel_aligned_and_conflict(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule)
    case = _exact_case(make_case)
    kb = make_kb(rules=[rule], cases=[case])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)

    aligned_mock = MockLLMAdapter(
        [{"mode": "aligned", "decision": "AL", "reasoning": "same", "confidence": 0.9}]
    )
    aligned = await ParallelStrategy().process(cell, knowledge, aligned_mock)
    assert aligned.routing_decision == "suggest"
    assert aligned.primary == "AL"
    assert len(aligned.llm_calls) == 1
    assert aligned.mediation["confidence"] == 0.9
    assert aligned.mediation["severity"] == "none"

    conflict_mock = MockLLMAdapter(
        [
            {
                "mode": "conflict",
                "decision": "sources disagree",
                "reasoning": "different",
                "confidence": 0.5,
            }
        ]
    )
    conflict = await ParallelStrategy().process(cell, knowledge, conflict_mock)
    assert conflict.routing_decision == "review"
    assert conflict.primary is None
    assert set(conflict.alternatives) == {"AL", "AK"}
    assert conflict.mediation["mode"] == "conflict"
    assert conflict.mediation["severity"] in {"low", "medium", "high"}


async def test_parallel_single_source_skips_llm(
    make_rule, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule)
    kb = make_kb(rules=[rule])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)
    mock = MockLLMAdapter([])

    outcome = await ParallelStrategy().process(cell, knowledge, mock)

    assert outcome.routing_decision == "suggest"
    assert outcome.primary == "AL"
    assert outcome.llm_skipped is True
    assert mock.prompts == []


async def test_parallel_invalid_json_falls_back_to_simple_analysis(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule)
    case = _exact_case(make_case)
    kb = make_kb(rules=[rule], cases=[case])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)
    mock = MockLLMAdapter(["not json", "still not json"])

    outcome = await ParallelStrategy().process(cell, knowledge, mock)

    assert outcome.routing_decision == "review"
    assert outcome.error
    assert len(mock.prompts) == 2


async def test_parallel_transport_error_falls_back(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule)
    case = _exact_case(make_case)
    kb = make_kb(rules=[rule], cases=[case])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)
    mock = MockLLMAdapter([LLMError("timeout")])

    outcome = await ParallelStrategy().process(cell, knowledge, mock)

    assert outcome.routing_decision == "review"
    assert "timeout" in (outcome.error or "")


async def test_role_aware_suggests_only_with_demonstrated_support(
    make_rule, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule)
    kb = make_kb(rules=[rule])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)

    supported = await RoleAwareStrategy().process(
        cell,
        knowledge,
        MockLLMAdapter([{"repair": "AL", "evidence": ["r1", "", "  "]}])
    )
    assert supported.routing_decision == "suggest"
    assert supported.primary == "AL"
    assert supported.verification.rule_support == "demonstrated"
    assert supported.verification.evidence_ids == ["r1"]

    unsupported = await RoleAwareStrategy().process(
        cell, knowledge, MockLLMAdapter([{"repair": "AK", "evidence": []}])
    )
    assert unsupported.routing_decision == "review"
    assert unsupported.primary == "AK"
    assert unsupported.verification.case_support == "absent"


async def test_role_aware_retries_once_after_violation(
    make_rule, make_cell, make_kb, retriever
):
    rule = _upper_rule(
        make_rule,
        constraints=OutputConstraints(allowed_values=["AL"]),
    )
    kb = make_kb(rules=[rule])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)
    mock = MockLLMAdapter(
        [
            {"repair": "AZ", "evidence": ["r1"]},
            {"repair": "AL", "evidence": ["r1"]},
        ]
    )

    outcome = await RoleAwareStrategy().process(cell, knowledge, mock)

    assert outcome.routing_decision == "suggest"
    assert outcome.primary == "AL"
    assert len(mock.prompts) == 2
    assert "violated" in mock.prompts[1]
    assert len(outcome.llm_calls) == 2


async def test_role_aware_transport_error_is_reviewed(
    make_rule, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule)
    kb = make_kb(rules=[rule])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)
    mock = MockLLMAdapter([LLMError("timeout")])

    outcome = await RoleAwareStrategy().process(cell, knowledge, mock)

    assert outcome.routing_decision == "review"
    assert outcome.primary is None
    assert "timeout" in (outcome.error or "")


async def test_role_aware_requires_model(make_cell, make_kb, retriever):
    kb = make_kb()
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)
    with pytest.raises(LLMConfigurationError):
        await RoleAwareStrategy().process(cell, knowledge, None)


def test_knowledge_conditions(make_rule, make_case, make_cell, make_kb, retriever):
    cell = make_cell(value="al")
    rule = _upper_rule(make_rule)

    k1 = compute_candidate_set(
        cell, retriever.retrieve(make_kb(rules=[rule]), cell)
    )
    assert k1.knowledge_condition == "K1"

    k2 = compute_candidate_set(
        cell, retriever.retrieve(make_kb(cases=[_exact_case(make_case)]), cell)
    )
    assert k2.knowledge_condition == "K2"

    k3 = compute_candidate_set(
        cell,
        retriever.retrieve(
            make_kb(rules=[rule], cases=[_exact_case(make_case, corrected="AL")]),
            cell,
        ),
    )
    assert k3.knowledge_condition == "K3"

    k4 = compute_candidate_set(
        cell,
        retriever.retrieve(
            make_kb(rules=[rule], cases=[_exact_case(make_case, corrected="AK")]),
            cell,
        ),
    )
    assert k4.knowledge_condition == "K4"

    k5 = compute_candidate_set(cell, retriever.retrieve(make_kb(), cell))
    assert k5.knowledge_condition == "K5"


def test_out_of_context_only_case_is_k4(make_case, make_cell, make_kb, retriever):
    case = make_case(
        "c-de",
        "state",
        "al",
        "AK",
        row_context={"country": "DE"},
    )
    cell = make_cell(value="al", context={"country": "CH"})
    knowledge = retriever.retrieve(make_kb(cases=[case]), cell)
    candidates = compute_candidate_set(cell, knowledge)
    assert candidates.case_candidate is None
    assert candidates.knowledge_condition == "K4"


async def test_all_strategies_receive_the_same_candidate_pools(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rule = _upper_rule(make_rule)
    case = _exact_case(make_case)
    kb = make_kb(rules=[rule], cases=[case])
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(kb, cell)

    sequential = await SequentialStrategy().process(
        cell, knowledge, MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    )
    parallel = await ParallelStrategy().process(
        cell, knowledge, MockLLMAdapter([{"mode": "aligned", "decision": "AL"}])
    )
    role_aware = await RoleAwareStrategy().process(
        cell, knowledge, MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    )

    for outcome in (sequential, parallel, role_aware):
        assert outcome.rule_execution.applied_rule_ids == ["r1"]
        assert outcome.case_candidate is not None
        assert outcome.case_candidate.value == "AK"
        assert outcome.knowledge_condition == "K4"
