from research.llm import MockLLMAdapter
from research.models import OutputConstraints, TransformSpec
from research.strategies import (
    ConferenceParallelStrategy,
    EvidenceParallelStrategy,
    MediationStrategy,
    RoleAwareStrategy,
    SequentialStrategy,
    list_strategies,
)
from research.rule_engine import adapt_case, execute_rules
from research.verification import RepairVerifier


def _upper_rule(make_rule, certification=None):
    return make_rule(
        "r1",
        "state",
        description="State codes are uppercase.",
        rule_type="executable",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "upper"}),
        certification=certification or {},
    )


def _certified():
    return {
        "certified": True,
        "clean_value_preservation": True,
        "repair_precision": 0.97,
        "validation_source": "development_split",
        "applications": 3,
    }


def _knowledge(make_rule, make_case, make_cell, make_kb, retriever, *, rule=True, case=True, case_corrected="AL"):
    rules = [_upper_rule(make_rule)] if rule else []
    cases = [make_case("c1", "state", "al", case_corrected)] if case else []
    kb = make_kb(rules, cases)
    cell = make_cell(value="al")
    return cell, retriever.retrieve(kb, cell)


def test_registry_labels_historical_and_new_control():
    infos = {item.name: item for item in list_strategies()}
    assert set(infos) == {
        "mediation",
        "sequential",
        "parallel",
        "evidence_parallel",
        "role_aware",
    }
    assert infos["parallel"].is_default is False
    assert "historical" in infos["parallel"].description.lower()
    assert "control" in infos["evidence_parallel"].description.lower()
    assert infos["mediation"].is_default is True


async def test_mediation_aligned_conflicting_and_insufficient(
    make_rule, make_case, make_cell, make_kb, retriever
):
    cell, knowledge = _knowledge(make_rule, make_case, make_cell, make_kb, retriever)

    aligned = await MediationStrategy().process(
        cell,
        knowledge,
        MockLLMAdapter(
            [
                {
                    "mode": "aligned",
                    "repair": "AL",
                    "evidence": ["r1"],
                    "justification": "rule and case agree",
                }
            ]
        ),
    )
    assert aligned.mediation_result is not None
    assert aligned.mediation_result.state == "aligned"
    assert aligned.primary == "AL"
    assert aligned.routing_decision == "suggest"

    conflicting = await MediationStrategy().process(
        cell,
        knowledge,
        MockLLMAdapter(
            [
                {
                    "mode": "conflicting",
                    "repair": "AL",
                    "evidence": ["r1", "c1"],
                    "justification": "sources disagree",
                    "dkb_interpretation": "uppercase",
                    "cl_pattern": "full name",
                    "disagreement": "different target values",
                }
            ]
        ),
    )
    assert conflicting.mediation_result is not None
    assert conflicting.mediation_result.state == "conflicting"
    assert conflicting.primary is None
    assert conflicting.routing_decision == "review"
    assert conflicting.mediation_result.disagreement

    insufficient = await MediationStrategy().process(
        cell,
        knowledge,
        MockLLMAdapter(
            [
                {
                    "mode": "insufficient",
                    "repair": "AL",
                    "evidence": [],
                    "justification": "no relevant evidence",
                }
            ]
        ),
    )
    assert insufficient.mediation_result is not None
    assert insufficient.mediation_result.state == "insufficient"
    assert insufficient.mediation_result.unsupported is True
    assert insufficient.primary == "AL"
    assert insufficient.routing_decision == "review"


async def test_mediation_retries_repair_when_conflict_has_no_matching_evidence(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rule = make_rule(
        "r1",
        "road",
        description="Use full street-type words.",
        rule_type="textual",
    )
    unrelated = make_case("c1", "road", "E Greg St", "East Greg Street")
    cell = make_cell(column="road", value="Hennepin Ave South")
    knowledge = retriever.retrieve(make_kb([rule], [unrelated]), cell)
    mock = MockLLMAdapter(
        [
            {
                "mode": "conflicting",
                "repair": None,
                "evidence": ["R1", "C1"],
                "justification": "the rule and the correction disagree",
                "disagreement": "R1 vs C1",
            },
            {"repair": "Hennepin Avenue South"},
        ]
    )

    outcome = await MediationStrategy().process(cell, knowledge, mock)

    assert outcome.primary == "Hennepin Avenue South"
    assert outcome.routing_decision == "suggest"
    assert outcome.mediation_result is not None
    assert outcome.mediation_result.state == "aligned"
    assert len(outcome.llm_calls) == 2
    assert outcome.llm_calls[1].prompt_version == "astraclean-mediation-retry.v1"


async def test_mediation_keeps_supported_conflict_for_review(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rule = make_rule(
        "r1",
        "road",
        description="Use full street-type words.",
        rule_type="textual",
    )
    matching = make_case("c1", "road", "Hennepin Ave South", "Hennepin Avenue")
    cell = make_cell(column="road", value="Hennepin Ave South")
    knowledge = retriever.retrieve(make_kb([rule], [matching]), cell)
    mock = MockLLMAdapter(
        [
            {
                "mode": "conflicting",
                "repair": None,
                "evidence": ["R1", "C1"],
                "justification": "the rule and the matching correction disagree",
                "disagreement": "R1 vs C1",
            }
        ]
    )

    outcome = await MediationStrategy().process(cell, knowledge, mock)

    assert outcome.primary is None
    assert outcome.routing_decision == "review"
    assert outcome.mediation_result is not None
    assert outcome.mediation_result.state == "conflicting"
    assert len(outcome.llm_calls) == 1


async def test_mediation_marks_executable_noop_as_unchanged(
    make_rule, make_cell, make_kb, retriever
):
    rule = make_rule(
        "r1",
        "state",
        description="State codes are uppercase.",
        rule_type="executable",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "upper"}),
        output_constraints=OutputConstraints(regex="^[A-Z]+$"),
    )
    cell = make_cell(value="AL")
    knowledge = retriever.retrieve(make_kb([rule]), cell)
    mock = MockLLMAdapter([])

    outcome = await MediationStrategy().process(cell, knowledge, mock)

    assert outcome.primary == "AL"
    assert outcome.routing_decision == "suggest"
    assert outcome.decision_reason == "already_valid"
    assert outcome.llm_skipped is True
    assert mock.prompts == []
    assert outcome.mediation_result is not None
    assert outcome.mediation_result.state == "aligned"


async def test_mediation_marks_constraint_satisfied_value_unchanged(
    make_rule, make_cell, make_kb, retriever
):
    rule = make_rule(
        "r1",
        "postcode",
        description="US ZIP codes are five digits.",
        rule_type="textual",
        output_constraints=OutputConstraints(regex=r"^\d{5}$"),
    )
    cell = make_cell(column="postcode", value="04011")
    knowledge = retriever.retrieve(make_kb([rule]), cell)
    mock = MockLLMAdapter([])

    outcome = await MediationStrategy().process(cell, knowledge, mock)

    assert outcome.primary == "04011"
    assert outcome.routing_decision == "suggest"
    assert outcome.decision_reason == "already_valid"
    assert mock.prompts == []


async def test_mediation_does_not_short_circuit_when_case_proposes_a_change(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rule = make_rule(
        "r1",
        "state",
        description="State codes are lowercase.",
        rule_type="executable",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "lower"}),
    )
    case = make_case("c1", "state", "paris", "PARIS")
    cell = make_cell(value="paris")
    knowledge = retriever.retrieve(make_kb([rule], [case]), cell)
    mock = MockLLMAdapter(
        [
            {
                "mode": "aligned",
                "repair": "PARIS",
                "evidence": ["c1"],
                "justification": "the correction applies",
            }
        ]
    )

    outcome = await MediationStrategy().process(cell, knowledge, mock)

    assert outcome.primary == "PARIS"
    assert outcome.decision_reason != "already_valid"
    assert len(mock.prompts) == 1


async def test_mediation_instruction_prevents_unchanged_short_circuit(
    make_rule, make_cell, make_kb, retriever
):
    rule = make_rule(
        "r1",
        "state",
        description="State codes are uppercase.",
        rule_type="executable",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "upper"}),
        output_constraints=OutputConstraints(regex="^[A-Z]+$"),
    )
    cell = make_cell(value="AL").model_copy(
        update={"instruction": "Lowercase every value in this run."}
    )
    knowledge = retriever.retrieve(make_kb([rule]), cell)
    mock = MockLLMAdapter(
        [
            {
                "mode": "aligned",
                "repair": "al",
                "evidence": ["r1"],
                "justification": "follows the run instruction",
            }
        ]
    )

    outcome = await MediationStrategy().process(cell, knowledge, mock)

    assert outcome.primary == "al"
    assert outcome.decision_reason != "already_valid"
    assert len(mock.prompts) == 1


async def test_mediation_prompt_includes_run_instruction(
    make_rule, make_cell, make_kb, retriever
):
    rule = make_rule(
        "r1",
        "state",
        description="State codes are uppercase.",
        rule_type="executable",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "upper"}),
    )
    cell = make_cell(value="al").model_copy(
        update={"instruction": "Use full state names."}
    )
    knowledge = retriever.retrieve(make_kb([rule]), cell)
    mock = MockLLMAdapter(
        [{"mode": "aligned", "repair": "AL", "evidence": ["r1"], "justification": "x"}]
    )

    await MediationStrategy().process(cell, knowledge, mock)

    assert (
        "Target policy / instruction for this run: Use full state names."
        in mock.prompts[0]
    )


async def test_mediation_prefers_deterministic_repair_over_echoed_original(
    make_rule, make_cell, make_kb, retriever
):
    rule = make_rule(
        "r1",
        "region",
        description="US states use their full names.",
        rule_type="executable",
        transformation=TransformSpec(
            kind="token_mapping",
            params={"mapping": {"TX": "Texas"}, "case_sensitive": False},
        ),
    )
    cell = make_cell(column="region", value="TX")
    knowledge = retriever.retrieve(make_kb([rule]), cell)
    mock = MockLLMAdapter(
        [
            {
                "mode": "aligned",
                "repair": "TX",
                "evidence": ["r1"],
                "justification": "the value is already fine",
            }
        ]
    )

    outcome = await MediationStrategy().process(cell, knowledge, mock)

    assert outcome.primary == "Texas"
    assert outcome.routing_decision == "suggest"
    assert outcome.decision_reason == "mediation_aligned"


async def test_conference_baseline_repair_and_mediation(make_rule, make_case, make_cell, make_kb, retriever):
    cell, knowledge = _knowledge(make_rule, make_case, make_cell, make_kb, retriever)
    mock = MockLLMAdapter(
        [
            {"value": "AL"},
            {"mode": "conflict", "decision": "sources disagree", "reasoning": "x", "confidence": 0.5},
        ]
    )
    outcome = await ConferenceParallelStrategy().process(cell, knowledge, mock)
    assert outcome.primary == "AL"
    assert outcome.routing_decision == "suggest"  # historical behavior
    assert len(outcome.llm_calls) == 2
    assert outcome.llm_calls[0].prompt_text
    assert '"guidance"' in outcome.llm_calls[0].prompt_text
    assert "State codes are uppercase." in outcome.llm_calls[0].prompt_text
    assert "al" in outcome.llm_calls[0].prompt_text
    assert outcome.mediation["mode"] == "conflict"
    assert outcome.mediation["historical"] is True


async def test_repair_prompt_includes_optional_instruction(make_rule, make_case, make_cell, make_kb, retriever):
    cell, knowledge = _knowledge(make_rule, make_case, make_cell, make_kb, retriever)
    instructed = cell.model_copy(update={"instruction": "Use full state names."})
    mock = MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    await RoleAwareStrategy().process(instructed, knowledge, mock)
    assert "Target policy / instruction: Use full state names." in mock.prompts[0]

    plain = cell.model_copy(update={"instruction": None})
    mock_plain = MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    await RoleAwareStrategy().process(plain, knowledge, mock_plain)
    assert "Target policy / instruction:" not in mock_plain.prompts[0]


async def test_conference_baseline_single_source_and_no_evidence(make_rule, make_case, make_cell, make_kb, retriever):
    cell, knowledge = _knowledge(
        make_rule, make_case, make_cell, make_kb, retriever, case=False
    )
    single = await ConferenceParallelStrategy().process(
        cell, knowledge, MockLLMAdapter([{"value": "AL"}])
    )
    assert single.primary == "AL"
    assert len(single.llm_calls) == 1
    assert single.mediation["mode"] == "aligned"

    empty_cell = make_cell(cell_id="empty", value="al")
    empty_knowledge = retriever.retrieve(make_kb(), empty_cell)
    no_evidence = await ConferenceParallelStrategy().process(
        empty_cell, empty_knowledge, MockLLMAdapter([{"value": "AL"}])
    )
    assert no_evidence.primary == "AL"
    assert len(no_evidence.llm_calls) == 1


async def test_evidence_parallel_uses_textual_evidence(make_rule, make_case, make_cell, make_kb, retriever):
    # Textual rule only; the historical candidate gate would have no source.
    rule = make_rule("r1", "state", description="State codes are uppercase.")
    case = make_case("c1", "state", "al", "AL")
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(make_kb([rule], [case]), cell)
    mock = MockLLMAdapter(
        [{"repair": "AL", "evidence": ["r1"], "conflict_summary": ""}]
    )
    outcome = await EvidenceParallelStrategy().process(cell, knowledge, mock)
    assert outcome.primary == "AL"
    assert outcome.routing_decision == "suggest"
    assert len(outcome.llm_calls) == 1
    assert "State codes are uppercase." in outcome.llm_calls[0].prompt_text

    conflict = await EvidenceParallelStrategy().process(
        cell,
        knowledge,
        MockLLMAdapter(
            [{"repair": "AL", "evidence": ["r1"], "conflict_summary": "sources disagree"}]
        ),
    )
    assert conflict.routing_decision == "review"
    assert conflict.decision_reason == "evidence_parallel_conflict"


def test_rule_and_case_support_are_independent(make_rule, make_case, make_cell, make_kb, retriever):
    rule_cell, rule_knowledge = _knowledge(
        make_rule, make_case, make_cell, make_kb, retriever, case=False
    )
    rule_execution = execute_rules(
        [rule_cell and rule_knowledge.rules[0].rule], "al", {}, column="state"
    )
    profile = RepairVerifier().verify(
        rule_cell,
        "AL",
        rule_knowledge,
        evidence_ids=["r1"],
        rule_execution=rule_execution,
    )
    assert profile.rule_support == "demonstrated"
    assert profile.case_support == "absent"

    case_cell, case_knowledge = _knowledge(
        make_rule, make_case, make_cell, make_kb, retriever, rule=False
    )
    case_candidate = adapt_case(case_knowledge.cases[0].case, "al")
    case_profile = RepairVerifier().verify(
        case_cell,
        "AL",
        case_knowledge,
        evidence_ids=["c1"],
        case_candidate=case_candidate,
    )
    assert case_profile.rule_support == "absent"
    assert case_profile.case_support == "demonstrated"


def test_both_conflict_and_out_of_context_verification(make_rule, make_case, make_cell, make_kb, retriever):
    cell, both_knowledge = _knowledge(
        make_rule, make_case, make_cell, make_kb, retriever, case_corrected="AK"
    )
    rule_execution = execute_rules(
        [both_knowledge.rules[0].rule], "al", {}, column="state"
    )
    case_candidate = adapt_case(both_knowledge.cases[0].case, "al")
    conflict = RepairVerifier().verify(
        cell,
        "AL",
        both_knowledge,
        evidence_ids=["r1"],
        rule_execution=rule_execution,
        case_candidate=case_candidate,
    )
    assert conflict.rule_support == "demonstrated"
    assert conflict.case_support == "absent"
    assert "conflicting_rule_case_candidates" in conflict.violations
    assert conflict.requires_review is True

    out_case = make_case(
        "c-out", "state", "al", "AL", row_context={"country": "DE"}
    )
    out_cell = make_cell(value="al", context={"country": "CH"})
    out_knowledge = retriever.retrieve(make_kb(cases=[out_case]), out_cell)
    out_profile = RepairVerifier().verify(
        out_cell, "AL", out_knowledge, evidence_ids=["c-out"]
    )
    assert out_profile.case_support == "absent"
    assert out_profile.scope_check == "fail"
    assert any(v.startswith("out_of_context_evidence:") for v in out_profile.violations)


def test_numeric_unknown_is_not_a_pass(make_rule, make_case, make_cell, make_kb, retriever):
    case = make_case("c-ml", "ounces", "355 ml", "12.01")
    cell = make_cell(cell_id="c1", column="ounces", value="355 ml")
    knowledge = retriever.retrieve(make_kb(cases=[case]), cell)
    case_candidate = adapt_case(case, "355 ml")
    profile = RepairVerifier().verify(
        cell,
        "12.01",
        knowledge,
        evidence_ids=["c-ml"],
        case_candidate=case_candidate,
    )
    assert profile.case_support == "demonstrated"
    assert profile.semantic_preservation == "unknown"
    assert profile.semantic_risk == "numeric_unverified"
    assert profile.requires_review is True
    assert any("numeric" in reason for reason in profile.review_reasons)


async def test_role_aware_uses_rule_or_case_support(make_rule, make_case, make_cell, make_kb, retriever):
    rule_cell, rule_knowledge = _knowledge(
        make_rule, make_case, make_cell, make_kb, retriever, case=False
    )
    rule_outcome = await RoleAwareStrategy().process(
        rule_cell, rule_knowledge, MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    )
    assert rule_outcome.routing_decision == "suggest"
    assert rule_outcome.decision_reason == "verified_rule_support"
    assert rule_outcome.verification.case_support == "absent"

    case_cell, case_knowledge = _knowledge(
        make_rule, make_case, make_cell, make_kb, retriever, rule=False
    )
    case_outcome = await RoleAwareStrategy().process(
        case_cell, case_knowledge, MockLLMAdapter([{"repair": "AL", "evidence": ["c1"]}])
    )
    assert case_outcome.routing_decision == "suggest"
    assert case_outcome.decision_reason == "verified_case_support"


async def test_role_aware_conflict_out_of_context_and_no_knowledge(
    make_rule, make_case, make_cell, make_kb, retriever
):
    cell, conflict_knowledge = _knowledge(
        make_rule, make_case, make_cell, make_kb, retriever, case_corrected="AK"
    )
    conflict = await RoleAwareStrategy().process(
        cell, conflict_knowledge, MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    )
    assert conflict.routing_decision == "review"
    assert "conflicting_rule_case_candidates" in conflict.verification.violations

    out_case = make_case(
        "c-out", "state", "al", "AL", row_context={"country": "DE"}
    )
    out_cell = make_cell(value="al", context={"country": "CH"})
    out_knowledge = retriever.retrieve(make_kb(cases=[out_case]), out_cell)
    out = await RoleAwareStrategy().process(
        out_cell, out_knowledge, MockLLMAdapter([{"repair": "AL", "evidence": []}])
    )
    assert out.routing_decision == "review"
    assert out.verification.case_support == "absent"

    no_cell = make_cell(cell_id="none", value="al")
    no_knowledge = retriever.retrieve(make_kb(), no_cell)
    none = await RoleAwareStrategy().process(
        no_cell, no_knowledge, MockLLMAdapter([{"repair": "AL", "evidence": []}])
    )
    assert none.routing_decision == "review"
    assert none.verification.rule_support == "absent"
    assert none.verification.case_support == "absent"


async def test_role_aware_reviews_unverified_numeric(make_rule, make_case, make_cell, make_kb, retriever):
    case = make_case("c-ml", "ounces", "355 ml", "12.01")
    cell = make_cell(cell_id="c1", column="ounces", value="355 ml")
    knowledge = retriever.retrieve(make_kb(cases=[case]), cell)
    outcome = await RoleAwareStrategy().process(
        cell, knowledge, MockLLMAdapter([{"repair": "12.01", "evidence": ["c-ml"]}])
    )
    assert outcome.routing_decision == "review"
    assert outcome.verification.semantic_risk == "numeric_unverified"


async def test_sequential_fast_path_requires_traceable_certification(
    make_rule, make_cell, make_kb, retriever
):
    certified_rule = _upper_rule(make_rule, certification=_certified())
    cell = make_cell(value="al")
    knowledge = retriever.retrieve(make_kb([certified_rule]), cell)
    fast = await SequentialStrategy().process(cell, knowledge, MockLLMAdapter([]))
    assert fast.routing_decision == "suggest"
    assert fast.llm_skipped is True

    uncertified = _upper_rule(
        make_rule,
        certification={
            "certified": True,
            "clean_value_preservation": True,
            "repair_precision": 0.99,
            "applications": 3,
        },
    )
    knowledge2 = retriever.retrieve(make_kb([uncertified]), cell)
    fallback = await SequentialStrategy().process(
        cell, knowledge2, MockLLMAdapter([{"repair": "AL", "evidence": ["r1"]}])
    )
    assert fallback.llm_skipped is False
    assert len(fallback.llm_calls) == 1
