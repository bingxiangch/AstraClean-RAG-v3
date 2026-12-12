from pathlib import Path

import pytest

from research.evolution import (
    PromotionError,
    approve_candidate,
    classify_review_issue,
    discover_candidates,
    edit_candidate_scope,
    reject_candidate,
    set_rule_status,
    split_cases,
    submit_feedback,
)
from research.knowledge import KnowledgeRepository, KnowledgeRetriever
from research.llm import MockLLMAdapter
from research.models import (
    Case,
    Cell,
    FeedbackRequest,
    KnowledgeSpec,
    PromotionThresholds,
    ResearchRepairRequest,
    ReviewDecision,
    TransformSpec,
)
from research.rule_engine import execute_rules
from research.service import ResearchRepairService
from research.store import ResearchStore
from research.traces import TraceStore


def _state_cases(values, *, dataset="demo", column="state"):
    return [
        Case(
            case_id=f"{column}-{value}",
            column=column,
            dirty_value=value,
            corrected_value=value.upper(),
            dataset_scope=dataset,
            validation_source="human",
        )
        for value in values
    ]


def _split(cases, discovery_count):
    return {
        case.case_id: (
            "discovery" if index < discovery_count else "validation"
        )
        for index, case in enumerate(cases)
    }


def _thresholds(**overrides):
    data = dict(
        min_support=3,
        min_distinct_values=2,
        min_validation_applications=3,
        min_repair_precision=0.90,
        require_clean_value_preservation=True,
    )
    data.update(overrides)
    return PromotionThresholds(**data)


def _discover(cases, *, split=None, thresholds=None, clean_values=None, validate=True):
    return discover_candidates(
        cases,
        thresholds=thresholds or _thresholds(),
        split_override=split,
        clean_values=clean_values or [],
        validate=validate,
    )


def _service(tmp_path, store, mock):
    return ResearchRepairService(
        repository=KnowledgeRepository(tmp_path),
        retriever=KnowledgeRetriever(),
        trace_store=TraceStore(tmp_path / "traces"),
        adapter_resolver=lambda profile: mock,
        store=store,
    )


def test_discovery_validates_and_promotes_rule(store, tmp_path):
    values = ["al", "ak", "az", "ca", "co", "tx", "ny", "fl", "ga", "wa"]
    cases = _state_cases(values)
    for case in cases:
        store.save_case(case)
    split = _split(cases, 6)

    candidates, discovery_cases, validation_cases, assignments = _discover(
        cases, split=split
    )
    candidate = next(
        item
        for item in candidates
        if item.proposed_rule.transformation.kind == "case_normalization"
    )
    assert candidate.validation is not None
    assert candidate.validation.passed is True
    assert candidate.validation.validation_applications == 4
    assert candidate.validation.held_out_precision == 1.0
    assert candidate.validation.gates["clean_value_preservation"] is True
    assert set(case.case_id for case in discovery_cases).isdisjoint(
        case.case_id for case in validation_cases
    )
    assert assignments["state-al"] == "discovery"

    store.save_candidate(candidate)
    promoted, rule, covered = approve_candidate(
        store, candidate.candidate_id, actor="alice"
    )
    assert promoted.status == "promoted"
    assert rule.status == "active"
    assert rule.certification["certified"] is True
    assert covered
    assert store.list_cases(include_covered=False) == []

    service = _service(tmp_path, store, MockLLMAdapter([]))
    knowledge = service.load_knowledge(KnowledgeSpec(store=True, dataset="demo"))
    assert [item.rule_id for item in knowledge.rules] == [rule.rule_id]
    assert knowledge.cases
    assert all(case.covered_by_rule == rule.rule_id for case in knowledge.cases)
    retrieved = KnowledgeRetriever().retrieve(
        knowledge,
        Cell(cell_id="new", column="state", value="il", dataset="demo"),
    )
    assert [item.rule.rule_id for item in retrieved.rules] == [rule.rule_id]
    execution = execute_rules(
        knowledge.rules, "il", {}, column="state", dataset="demo"
    )
    assert execution.status == "applied"
    assert execution.value == "IL"


def test_overgeneralized_candidate_is_rejected(store):
    discovery_cases = _state_cases(["al", "ak", "az"])
    validation_cases = [
        Case(
            case_id=f"val-{value}",
            column="state",
            dirty_value=value,
            corrected_value=corrected,
            dataset_scope="demo",
            validation_source="human",
        )
        for value, corrected in [
            ("ny", "New York"),
            ("fl", "Florida"),
            ("ga", "Georgia"),
            ("wa", "Washington"),
        ]
    ]
    cases = discovery_cases + validation_cases
    split = {
        **{case.case_id: "discovery" for case in discovery_cases},
        **{case.case_id: "validation" for case in validation_cases},
    }
    candidates, _, _, _ = _discover(cases, split=split, clean_values=[])
    candidate = candidates[0]
    assert candidate.validation.passed is False
    assert candidate.validation.held_out_precision == 0.0
    assert candidate.validation.counterexamples
    assert candidate.validation.gates["min_repair_precision"] is False
    store.save_candidate(candidate)
    with pytest.raises(PromotionError):
        approve_candidate(store, candidate.candidate_id)


def test_no_validation_applications_is_unverified_not_perfect(store):
    cases = _state_cases(["al", "ak", "az", "ca", "co", "tx"])
    split = {case.case_id: "discovery" for case in cases}
    candidates, _, validation_cases, _ = _discover(cases, split=split)
    assert validation_cases == []
    candidate = candidates[0]
    assert candidate.status == "unverified"
    assert candidate.validation.validation_applications == 0
    assert candidate.validation.held_out_precision is None
    assert candidate.validation.passed is False
    store.save_candidate(candidate)
    with pytest.raises(PromotionError):
        approve_candidate(store, candidate.candidate_id)


def test_clean_value_preservation_blocks_promotion(store):
    dirty_values = ["U.S.A.", "U.K.", "E.U.", "A.B.", "C.D.", "F.G."]
    cases = [
        Case(
            case_id=f"code-{index}",
            column="code",
            dirty_value=value,
            corrected_value=value.replace(".", ""),
            dataset_scope="demo",
            validation_source="human",
        )
        for index, value in enumerate(dirty_values)
    ]
    split = _split(cases, 3)
    candidates, _, _, _ = _discover(
        cases,
        split=split,
        clean_values=[
            {"value": "U.S.A.", "column": "code", "dataset": "demo"}
        ],
    )
    candidate = candidates[0]
    assert candidate.proposed_rule.transformation.kind == "character_normalization"
    assert candidate.validation.preservation_violations
    assert candidate.validation.gates["clean_value_preservation"] is False
    assert candidate.validation.passed is False
    store.save_candidate(candidate)
    with pytest.raises(PromotionError):
        approve_candidate(store, candidate.candidate_id)


def test_exact_mappings_are_not_promoted():
    cases = [
        Case(
            case_id=f"phone-{index}",
            column="phone",
            dirty_value=dirty,
            corrected_value=clean,
            dataset_scope="demo",
            validation_source="human",
        )
        for index, (dirty, clean) in enumerate(
            [
                ("2053258100", "205-325-8100"),
                ("256/386/4556", "256-386-4556"),
                ("334.793.8701", "334-793-8701"),
                ("9075551212", "907-555-1212"),
            ]
        )
    ]
    candidates, _, _, _ = _discover(cases, split=_split(cases, 2))
    assert candidates == []


def test_naive_candidate_cannot_be_approved(store):
    cases = _state_cases(["al", "ak", "az", "ca", "co"])
    candidates, _, _, _ = _discover(
        cases, split={case.case_id: "discovery" for case in cases}, validate=False
    )
    candidate = candidates[0]
    assert candidate.validation.validation_mode == "naive"
    store.save_candidate(candidate)
    with pytest.raises(PromotionError):
        approve_candidate(store, candidate.candidate_id)


def test_lifecycle_disable_activate_revoke(store):
    cases = _state_cases(["al", "ak", "az", "ca", "co", "tx", "ny", "fl"])
    for case in cases:
        store.save_case(case)
    candidates, _, _, _ = _discover(cases, split=_split(cases, 4))
    candidate = next(
        item for item in candidates if item.validation and item.validation.passed
    )
    store.save_candidate(candidate)
    _, rule, covered = approve_candidate(store, candidate.candidate_id)
    assert covered

    disabled = set_rule_status(store, rule.rule_id, "disabled", reason="manual")
    assert disabled.status == "disabled"
    assert len(store.list_cases(include_covered=False)) == len(cases)

    active = set_rule_status(store, rule.rule_id, "active", reason="reviewed")
    assert active.status == "active"
    assert store.list_cases(include_covered=False) == []

    revoked = set_rule_status(store, rule.rule_id, "revoked", reason="wrong")
    assert revoked.status == "revoked"
    assert len(store.list_cases(include_covered=False)) == len(cases)
    with pytest.raises(PromotionError):
        set_rule_status(store, rule.rule_id, "active")
    assert any(
        event.action == "lifecycle:revoked"
        for event in store.list_audit(entity_type="rule", entity_id=rule.rule_id)
    )


def test_edit_scope_revalidates(store):
    cases = _state_cases(["al", "ak", "az", "ca", "co", "tx", "ny", "fl"])
    for case in cases:
        store.save_case(case)
    candidates, _, _, _ = _discover(cases, split=_split(cases, 4))
    candidate = next(
        item for item in candidates if item.validation and item.validation.passed
    )
    store.save_candidate(candidate)

    narrowed = edit_candidate_scope(
        store, candidate.candidate_id, dataset_scope="other", actor="alice"
    )
    assert narrowed.validation.validation_applications == 0
    assert narrowed.validation.passed is False

    restored = edit_candidate_scope(
        store, candidate.candidate_id, dataset_scope="demo", actor="alice"
    )
    assert restored.validation.passed is True
    assert restored.status == "candidate"


def test_reject_candidate_creates_no_rule(store):
    cases = _state_cases(["al", "ak", "az", "ca", "co"])
    candidates, _, _, _ = _discover(cases, split=_split(cases, 2))
    candidate = candidates[0]
    store.save_candidate(candidate)
    rejected = reject_candidate(
        store, candidate.candidate_id, actor="alice", reason="not enough evidence"
    )
    assert rejected.status == "rejected"
    assert store.list_rules() == []
    with pytest.raises(PromotionError):
        approve_candidate(store, candidate.candidate_id)


def test_feedback_accept_edit_reject_defer(store):
    accepted = submit_feedback(
        store,
        FeedbackRequest(
            cell_id="c1",
            dataset="demo",
            column="state",
            dirty_value="al",
            proposed_value="AL",
            decision="accept",
            reviewer="alice",
        ),
    )
    assert accepted.case is not None
    assert accepted.case.corrected_value == "AL"
    assert accepted.review.status == "accepted"

    edited = submit_feedback(
        store,
        FeedbackRequest(
            cell_id="c2",
            dataset="demo",
            column="state",
            dirty_value="ak",
            proposed_value="AK",
            final_value="Alaska",
            decision="edit",
            reviewer="alice",
        ),
    )
    assert edited.case is not None
    assert edited.case.corrected_value == "Alaska"

    rejected = submit_feedback(
        store,
        FeedbackRequest(
            cell_id="c3",
            dataset="demo",
            column="state",
            dirty_value="az",
            proposed_value="AZ",
            decision="reject",
            reviewer="alice",
        ),
    )
    assert rejected.case is None
    assert rejected.review.status == "rejected"

    deferred = submit_feedback(
        store,
        FeedbackRequest(
            cell_id="c4",
            dataset="demo",
            column="state",
            dirty_value="ca",
            proposed_value="CA",
            decision="defer",
            reviewer="alice",
        ),
    )
    assert deferred.case is None
    assert deferred.review.status == "deferred"

    confirmed = submit_feedback(
        store,
        FeedbackRequest(
            cell_id="c6",
            dataset="demo",
            column="state",
            dirty_value="wa",
            row_context={"country": "US"},
            decision="confirm",
            reviewer="alice",
        ),
    )
    assert confirmed.case is None
    assert confirmed.confirmed_value is not None
    assert confirmed.confirmed_value.value == "wa"
    assert confirmed.review.status == "confirmed"
    assert store.list_confirmed_values(dataset="demo", column="state")[0].value == "wa"

    oracle = submit_feedback(
        store,
        FeedbackRequest(
            cell_id="c5",
            dataset="demo",
            column="state",
            dirty_value="co",
            proposed_value="CO",
            decision="accept",
            validation_source="oracle_simulation",
            reviewer="oracle",
        ),
    )
    assert oracle.case.validation_source == "oracle_simulation"
    assert oracle.review.validation_source == "oracle_simulation"
    assert len(store.list_cases(validation_source="human")) == 2
    assert len(store.list_cases(validation_source="oracle_simulation")) == 1


async def test_service_enqueues_pending_review_and_feedback_updates_it(
    store, tmp_path, make_rule, make_cell
):
    rule = make_rule(
        "r1",
        "state",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "upper"}),
    )
    mock = MockLLMAdapter([{"repair": "AK", "evidence": []}])
    service = _service(tmp_path, store, mock)
    response = await service.repair(
        ResearchRepairRequest(
            strategy="role_aware",
            cells=[make_cell(cell_id="c1", value="al", dataset="demo")],
            knowledge=KnowledgeSpec(
                rules=[rule.model_dump(mode="json")], cases=[]
            ),
        )
    )
    result = response.results[0]
    assert result.routing_decision == "review"
    assert result.review_id is not None
    pending = store.list_reviews(status="pending")
    assert len(pending) == 1
    assert classify_review_issue(pending[0]) == "unsupported"

    feedback = submit_feedback(
        store,
        FeedbackRequest(
            run_id=response.run_id,
            cell_id="c1",
            dataset="demo",
            column="state",
            dirty_value="al",
            proposed_value="AK",
            final_value="AL",
            decision="edit",
            reviewer="alice",
        ),
    )
    assert feedback.case is not None
    assert len(store.list_reviews()) == 1
    assert store.list_reviews()[0].status == "edited"


def test_counterexamples_auto_disable_rule(store):
    cases = _state_cases(["al", "ak", "az", "ca", "co", "tx", "ny", "fl"])
    for case in cases:
        store.save_case(case)
    candidates, _, _, _ = _discover(cases, split=_split(cases, 4))
    candidate = next(
        item for item in candidates if item.validation and item.validation.passed
    )
    store.save_candidate(candidate)
    _, rule, _ = approve_candidate(store, candidate.candidate_id)

    for index in range(3):
        response = submit_feedback(
            store,
            FeedbackRequest(
                cell_id=f"counter-{index}",
                dataset="demo",
                column="state",
                dirty_value="al",
                proposed_value="AA",
                decision="accept",
                reviewer="alice",
            ),
        )
        assert response.counterexample_rule_ids == [rule.rule_id]

    updated = store.get_rule(rule.rule_id)
    assert updated.status == "disabled"
    assert len(updated.metadata["counterexamples"]) == 3
    assert store.list_cases(include_covered=False)
    assert any(
        event.action == "auto_disabled"
        for event in store.list_audit(entity_type="rule", entity_id=rule.rule_id)
    )


def test_review_issue_filters():
    def review(**overrides):
        data = dict(
            decision_id="d1",
            cell_id="c1",
            column="state",
            status="pending",
        )
        data.update(overrides)
        return ReviewDecision(**data)

    assert classify_review_issue(review()) == "pending"
    assert (
        classify_review_issue(
            review(violations=["constraint_failed:r1:allowed_values"])
        )
        == "constraint_violation"
    )
    assert (
        classify_review_issue(
            review(review_reasons=["candidate is not supported by rule"])
        )
        == "unsupported"
    )
    assert (
        classify_review_issue(review(violations=["out_of_context_evidence:c1"]))
        == "context_mismatch"
    )
    assert (
        classify_review_issue(review(violations=["conflicting_rules"]))
        == "rule_conflict"
    )
    assert classify_review_issue(review(status="deferred")) == "deferred"


def test_store_persists_across_reopen(store):
    case = _state_cases(["al"])[0]
    store.save_case(case)
    reopen = ResearchStore(store.db_path)
    assert [item.case_id for item in reopen.list_cases()] == [case.case_id]
    assert reopen.stats().cases_total == 1
    assert reopen.list_audit(entity_type="case", entity_id=case.case_id)
    reopen.close()


def test_split_groups_are_disjoint():
    cases = _state_cases(["al", "ak", "az", "ca", "co", "tx"])
    discovery, validation, assignments = split_cases(cases, discovery_fraction=0.5)
    assert set(case.case_id for case in discovery).isdisjoint(
        case.case_id for case in validation
    )
    assert len(assignments) == len(cases)


def test_full_knowledge_evolution_workflow(store, tmp_path):
    """Requirement workflow: CL -> discovery -> validation -> approval -> reuse
    -> counterexample disablement, with an invalid overgeneralized candidate
    rejected along the way."""

    # 1. Several validated corrections in the CL.
    valid_cases = _state_cases(
        ["al", "ak", "az", "ca", "co", "tx", "ny", "fl"]
    )
    for case in valid_cases:
        store.save_case(case)
    invalid_cases = [
        Case(
            case_id=f"city-{index}",
            column="city",
            dirty_value=value,
            corrected_value=corrected,
            dataset_scope="demo",
            validation_source="human",
        )
        for index, (value, corrected) in enumerate(
            [
                ("paris", "PARIS"),
                ("berlin", "BERLIN"),
                ("rome", "ROME"),
                ("madrid", "Madrid"),
                ("lisbon", "Lisbon"),
                ("vienna", "Vienna"),
                ("oslo", "Oslo"),
                ("dublin", "Dublin"),
            ]
        )
    ]
    for case in invalid_cases:
        store.save_case(case)
    split = {
        **{
            case.case_id: ("discovery" if index < 4 else "validation")
            for index, case in enumerate(valid_cases)
        },
        **{
            case.case_id: ("discovery" if index < 4 else "validation")
            for index, case in enumerate(invalid_cases)
        },
    }

    # 2-4. Discovery and independent validation.
    candidates, _, _, _ = _discover(
        valid_cases + invalid_cases, split=split
    )
    by_column = {
        candidate.proposed_rule.column: candidate
        for candidate in candidates
        if candidate.proposed_rule.column == "state"
    }
    valid_candidate = by_column["state"]
    invalid_candidate = next(
        candidate
        for candidate in candidates
        if candidate.proposed_rule.column == "city"
        and candidate.proposed_rule.transformation.params.get("mode") == "upper"
        and candidate.validation.support >= 3
    )
    assert valid_candidate.validation.passed is True
    assert invalid_candidate.validation.passed is False
    assert invalid_candidate.validation.held_out_precision == 0.0
    for candidate in candidates:
        store.save_candidate(candidate)
    with pytest.raises(PromotionError):
        approve_candidate(store, invalid_candidate.candidate_id)

    # 5-6. Explicit approval persists an active DKB rule.
    promoted, rule, covered = approve_candidate(
        store, valid_candidate.candidate_id, actor="alice"
    )
    assert promoted.status == "promoted"
    assert rule.status == "active"
    assert covered
    assert store.get_rule(rule.rule_id).status == "active"

    # 7. A later cleaning task retrieves and executes the promoted rule.
    service = _service(tmp_path, store, MockLLMAdapter([]))
    knowledge = service.load_knowledge(KnowledgeSpec(store=True, dataset="demo"))
    execution = execute_rules(
        knowledge.rules,
        "il",
        {},
        column="state",
        dataset="demo",
    )
    assert execution.status == "applied"
    assert execution.value == "IL"

    # 8. Later counterexamples disable the promoted rule.
    for index in range(3):
        submit_feedback(
            store,
            FeedbackRequest(
                cell_id=f"workflow-counter-{index}",
                dataset="demo",
                column="state",
                dirty_value="al",
                proposed_value="AA",
                decision="accept",
                reviewer="alice",
            ),
        )
    assert store.get_rule(rule.rule_id).status == "disabled"
