from research.models import (
    OutputConstraints,
    RetrievedCase,
    RetrievedKnowledge,
    RetrievedRule,
    RetrievalTrace,
    TransformSpec,
)
from research.rule_engine import execute_rules
from research.verification import RepairVerifier, generic_semantic_check


def _percent_rule(make_rule):
    return make_rule(
        rule_id="r-abv",
        column="abv",
        description="ABV must be stored as a fraction in [0, 1].",
        rule_type="executable",
        transformation=TransformSpec(
            kind="numeric_transformation",
            params={
                "scale": 0.01,
                "decimals": 3,
                "input_unit": "%",
                "output_unit": "",
            },
        ),
        output_constraints=OutputConstraints(min_value=0, max_value=1),
    )


def _knowledge(rule=None, case=None, out_of_context=False):
    rules = [RetrievedRule(rule=rule, score=0.9, text="rule text")] if rule else []
    cases = []
    out_ids = []
    if case is not None:
        cases.append(
            RetrievedCase(
                case=case,
                score=0.8,
                text="case text",
                context_status="out_of_context" if out_of_context else "in_context",
            )
        )
        if out_of_context:
            out_ids.append(case.case_id)
    return RetrievedKnowledge(
        rules=rules,
        cases=cases,
        trace=RetrievalTrace(
            rule_ids=[r.rule.rule_id for r in rules],
            case_ids=[c.case.case_id for c in cases],
            out_of_context_case_ids=out_ids,
        ),
    )


def test_percent_semantic_preservation_and_constraint(make_rule, make_cell):
    rule = _percent_rule(make_rule)
    cell = make_cell(cell_id="c1", column="abv", value="5.5%")
    knowledge = _knowledge(rule=rule)
    execution = execute_rules([rule], cell.value, {}, column=cell.column)

    good = RepairVerifier().verify(
        cell,
        "0.055",
        knowledge,
        evidence_ids=["r-abv"],
        rule_execution=execution,
    )
    assert good.rule_support == "demonstrated"
    assert good.semantic_preservation == "pass"
    assert good.scope_check == "pass"
    assert good.violations == []
    assert good.requires_review is False

    bad = RepairVerifier().verify(
        cell,
        "0.550",
        knowledge,
        evidence_ids=["r-abv"],
        rule_execution=execution,
    )
    assert bad.semantic_preservation == "fail"
    assert "semantic_preservation_failed" in bad.violations
    assert bad.requires_review is True


def test_unknown_semantic_check_is_not_a_pass():
    assert generic_semantic_check("5.5%", "0.055").status == "pass"
    assert generic_semantic_check("5.5%", "0.550").status == "fail"
    assert generic_semantic_check("AL", "AL").status == "unknown"
    assert generic_semantic_check("12.0 oz", "12.0").status == "unknown"


def test_constraint_failure_routes_to_review(make_rule, make_cell):
    rule = make_rule(
        rule_id="r-phone",
        column="phone",
        output_constraints=OutputConstraints(regex=r"^\d{3}-\d{3}-\d{4}$"),
    )
    cell = make_cell(cell_id="c1", column="phone", value="2053258100")
    knowledge = _knowledge(rule=rule)
    profile = RepairVerifier().verify(
        cell,
        "205-325-8100",
        knowledge,
        evidence_ids=["r-phone"],
    )
    # The value satisfies the regex; the point of this test is the explicit check.
    regex_checks = [
        check for check in profile.constraint_checks if check.constraint == "regex"
    ]
    assert regex_checks and regex_checks[0].status == "pass"

    failing = RepairVerifier().verify(
        cell,
        "2053258100",
        knowledge,
        evidence_ids=["r-phone"],
    )
    assert any(
        check.constraint == "regex" and check.status == "fail"
        for check in failing.constraint_checks
    )
    assert failing.requires_review is True


def test_evidence_provenance_is_checked(make_rule, make_cell):
    rule = _percent_rule(make_rule)
    cell = make_cell(cell_id="c1", column="abv", value="5.5%")
    knowledge = _knowledge(rule=rule)

    unknown = RepairVerifier().verify(
        cell, "0.055", knowledge, evidence_ids=["does-not-exist"]
    )
    assert unknown.scope_check == "fail"
    assert any(
        violation.startswith("unknown_evidence_id:") for violation in unknown.violations
    )


def test_out_of_context_evidence_is_rejected(make_rule, make_case, make_cell):
    rule = _percent_rule(make_rule)
    case = make_case(
        case_id="c-de",
        column="abv",
        dirty_value="5.5%",
        corrected_value="0.055",
        row_context={"country": "DE"},
    )
    cell = make_cell(
        cell_id="c1", column="abv", value="5.5%", context={"country": "CH"}
    )
    knowledge = _knowledge(rule=rule, case=case, out_of_context=True)
    profile = RepairVerifier().verify(
        cell,
        "0.055",
        knowledge,
        evidence_ids=["c-de"],
    )
    assert profile.scope_check == "fail"
    assert any(
        violation.startswith("out_of_context_evidence:")
        for violation in profile.violations
    )


def test_case_adaptation_counts_as_demonstrated_support(make_case, make_cell):
    from research.rule_engine import adapt_case

    case = make_case(
        case_id="c-abv",
        column="abv",
        dirty_value="5.5%",
        corrected_value="0.055",
    )
    cell = make_cell(cell_id="c1", column="abv", value="6.5%")
    knowledge = _knowledge(case=case)
    candidate = adapt_case(case, cell.value)
    assert candidate is not None and candidate.value == "0.065"

    profile = RepairVerifier().verify(
        cell,
        candidate.value,
        knowledge,
        evidence_ids=["c-abv"],
        case_candidate=candidate,
    )
    assert profile.case_support == "demonstrated"
    assert profile.support_case_ids == ["c-abv"]


def test_no_candidate_is_explicit(make_cell):
    cell = make_cell(cell_id="c1", column="abv", value="5.5%")
    profile = RepairVerifier().verify(cell, None, _knowledge())
    assert profile.violations == ["no_candidate"]
    assert profile.requires_review is True
