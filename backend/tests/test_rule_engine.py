from research.models import OutputConstraints, TransformSpec
from research.rule_engine import (
    adapt_case,
    apply_transformation,
    best_case_candidate,
    execute_rules,
    infer_transformations,
    preconditions_hold,
    rule_applies_to_cell,
    rule_is_certified,
)


def test_case_normalization_applies():
    spec = TransformSpec(kind="case_normalization", params={"mode": "upper"})
    result = apply_transformation(spec, "al")
    assert result.status == "applied"
    assert result.value == "AL"


def test_character_normalization_removes_only_declared_characters():
    spec = TransformSpec(
        kind="character_normalization",
        params={"remove": ["."], "normalize_whitespace": True},
    )
    result = apply_transformation(spec, "  U.S.A.  ")
    assert result.status == "applied"
    assert result.value == "USA"


def test_numeric_percentage_conversion_and_unit_guard():
    spec = TransformSpec(
        kind="numeric_transformation",
        params={
            "scale": 0.01,
            "decimals": 3,
            "input_unit": "%",
            "output_unit": "",
        },
    )
    applied = apply_transformation(spec, "5.5%")
    assert applied.status == "applied"
    assert applied.value == "0.055"
    missing_unit = apply_transformation(spec, "5.5")
    assert missing_unit.status == "not_applicable"


def test_numeric_zero_padding():
    spec = TransformSpec(
        kind="numeric_transformation",
        params={"scale": 1.0, "zero_pad": 5, "output_unit": ""},
    )
    result = apply_transformation(spec, "1907")
    assert result.status == "applied"
    assert result.value == "01907"


def test_token_mapping_is_whole_token_only():
    spec = TransformSpec(
        kind="token_mapping",
        params={"mapping": {"St": "Street"}, "case_sensitive": False},
    )
    assert apply_transformation(spec, "Main St.").value == "Main Street."
    assert apply_transformation(spec, "Stucco").status == "not_applicable"
    assert apply_transformation(spec, "1st").status == "not_applicable"


def test_exact_mapping_does_not_apply_to_other_values():
    spec = TransformSpec(
        kind="exact_value_mapping",
        params={"mapping": {"al": "AL"}, "case_sensitive": True},
    )
    assert apply_transformation(spec, "al").value == "AL"
    assert apply_transformation(spec, "ak").status == "not_applicable"


def test_domain_constraint_snaps_only_when_unique():
    unique = TransformSpec(
        kind="domain_constraint",
        params={
            "allowed_values": ["California", "Colorado", "Alabama"],
            "snap_unique": True,
            "max_edit_distance": 2,
        },
    )
    result = apply_transformation(unique, "californa")
    assert result.status == "applied"
    assert result.value == "California"

    ambiguous = TransformSpec(
        kind="domain_constraint",
        params={
            "allowed_values": ["cat", "cut"],
            "snap_unique": True,
            "max_edit_distance": 1,
        },
    )
    result = apply_transformation(ambiguous, "cit")
    assert result.status == "ambiguous"
    assert result.value is None


def test_rule_scope_and_preconditions(make_rule, make_cell):
    rule = make_rule(
        column="PhoneNumber",
        dataset_scope="hospital",
        context_scope={"country": "CH"},
        preconditions={"regex": r"^\d+$"},
    )
    wrong_column = make_cell(column="state", value="123")
    assert not rule_applies_to_cell(rule, wrong_column)

    wrong_context = make_cell(
        column="phonenumber", value="123", dataset="hospital", context={"country": "DE"}
    )
    assert not rule_applies_to_cell(rule, wrong_context)

    matching = make_cell(
        column="phone_number", value="123", dataset="Hospital", context={"country": "ch"}
    )
    assert rule_applies_to_cell(rule, matching)

    missing_context_key = make_cell(
        column="phonenumber", value="123", dataset="hospital", context={}
    )
    assert not rule_applies_to_cell(rule, missing_context_key)


def test_unknown_precondition_is_not_applicable():
    assert not preconditions_hold({"python_code": "1+1"}, "x", {})


def test_conflicting_same_kind_rules_are_reported(
    make_rule,
):
    upper = make_rule(
        rule_id="r-upper",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "upper"}),
    )
    lower = make_rule(
        rule_id="r-lower",
        transformation=TransformSpec(kind="case_normalization", params={"mode": "lower"}),
    )
    execution = execute_rules([upper, lower], "Al", {}, column="state")
    assert execution.status == "conflict"
    assert execution.value is None
    assert execution.conflicts


def test_inference_and_case_adaptation(make_case):
    specs = infer_transformations("5.5%", "0.055")
    assert specs[0].kind == "numeric_transformation"

    percent_case = make_case(
        case_id="c-percent",
        column="abv",
        dirty_value="5.5%",
        corrected_value="0.055",
    )
    adapted = adapt_case(percent_case, "6.5%")
    assert adapted is not None
    assert adapted.value == "0.065"

    token_case = make_case(
        case_id="c-street",
        column="street",
        dirty_value="Main St",
        corrected_value="Main Street",
    )
    adapted = adapt_case(token_case, "Oak St.")
    assert adapted is not None
    assert adapted.value == "Oak Street."

    exact_case = make_case(
        case_id="c-exact",
        dirty_value="al",
        corrected_value="AK",
    )
    assert adapt_case(exact_case, "al").value == "AK"
    assert adapt_case(exact_case, "ak") is None


def test_best_case_candidate_skips_out_of_context(make_case, make_cell):
    from research.models import RetrievedCase

    out_of_context = RetrievedCase(
        case=make_case(case_id="c-out", dirty_value="Main St", corrected_value="Main Street"),
        score=0.9,
        text="x",
        context_status="out_of_context",
    )
    in_context = RetrievedCase(
        case=make_case(case_id="c-in", dirty_value="Main St", corrected_value="Main Street"),
        score=0.5,
        text="x",
        context_status="in_context",
    )
    candidate = best_case_candidate([out_of_context, in_context], "Oak St")
    assert candidate is not None
    assert candidate.source_ids == ["c-in"]


def test_certification_gate(make_rule):
    certified = make_rule(
        certification={
            "certified": True,
            "clean_value_preservation": True,
            "repair_precision": 0.96,
            "validation_source": "development_split",
            "applications": 3,
        }
    )
    assert rule_is_certified(certified)

    no_preservation = make_rule(
        certification={
            "certified": True,
            "clean_value_preservation": False,
            "validation_source": "development_split",
            "applications": 3,
            "repair_precision": 0.96,
        }
    )
    assert not rule_is_certified(no_preservation)

    low_precision = make_rule(
        certification={
            "certified": True,
            "clean_value_preservation": True,
            "repair_precision": 0.90,
            "validation_source": "development_split",
            "applications": 3,
        }
    )
    assert not rule_is_certified(low_precision)

    no_source = make_rule(
        certification={
            "certified": True,
            "clean_value_preservation": True,
            "repair_precision": 0.96,
            "applications": 3,
        }
    )
    assert not rule_is_certified(no_source)


def test_output_constraint_checks_are_explicit(make_rule):
    from research.rule_engine import check_constraint

    rule = make_rule(
        output_constraints=OutputConstraints(
            allowed_values=["AL"], regex=r"[A-Z]{2}"
        )
    )
    assert check_constraint(rule, "AL").status == "pass"
    assert check_constraint(rule, "Al").status == "fail"
    assert check_constraint(make_rule(), "anything").status == "unknown"
