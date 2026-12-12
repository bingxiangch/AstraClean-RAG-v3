import pytest

from research.knowledge import (
    KnowledgeError,
    KnowledgeRetriever,
    build_inline_knowledge,
)


def test_retrieval_filters_column_status_scope_and_coverage(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rules = [
        make_rule("r-state", "state"),
        make_rule("r-revoked", "state", status="revoked"),
        make_rule("r-city", "city"),
        make_rule("r-other-dataset", "state", dataset_scope="tax"),
        make_rule("r-other-context", "state", context_scope={"country": "CH"}),
    ]
    cases = [
        make_case("c-active", "state", "al", "AL"),
        make_case("c-covered", "state", "ak", "AK", covered_by_rule="r-state"),
        make_case("c-inactive", "state", "az", "AZ", status="excluded"),
    ]
    kb = make_kb(rules, cases)
    cell = make_cell(
        column="state", value="al", dataset="hospital", context={"country": "DE"}
    )

    retrieved = retriever.retrieve(kb, cell, top_k_rules=10, top_k_cases=10)

    assert [item.rule.rule_id for item in retrieved.rules] == ["r-state"]
    assert [item.case.case_id for item in retrieved.cases] == [
        "c-active",
        "c-covered",
    ]
    assert retrieved.trace.excluded["rules_inactive"] == 1
    assert retrieved.trace.excluded["rules_other_column"] == 1
    assert retrieved.trace.excluded["rules_other_dataset"] == 1
    assert retrieved.trace.excluded["rules_out_of_context"] == 1
    assert retrieved.trace.excluded["cases_inactive"] == 1


def test_out_of_context_cases_are_kept_but_labelled(
    make_case, make_cell, make_kb, retriever
):
    case = make_case(
        "c-de", "street", "Main St", "Main Street", row_context={"country": "DE"}
    )
    kb = make_kb(cases=[case])
    cell = make_cell(
        column="street", value="Main St", context={"country": "CH"}, dataset="address"
    )

    retrieved = retriever.retrieve(kb, cell)

    assert len(retrieved.cases) == 1
    assert retrieved.cases[0].context_status == "out_of_context"
    assert retrieved.trace.out_of_context_case_ids == ["c-de"]
    assert retrieved.trace.filters["out_of_context_cases"] == 1


def test_top_k_limits_and_score_trace(
    make_rule, make_case, make_cell, make_kb, retriever
):
    rules = [make_rule("r1", "state"), make_rule("r2", "state")]
    cases = [make_case("c1", "state"), make_case("c2", "state")]
    kb = make_kb(rules, cases)
    cell = make_cell(column="state")

    retrieved = retriever.retrieve(kb, cell, top_k_rules=1, top_k_cases=1)

    assert len(retrieved.rules) == 1
    assert len(retrieved.cases) == 1
    assert "rule:r1" in retrieved.trace.scores or "rule:r2" in retrieved.trace.scores
    assert retrieved.trace.filters["top_k_rules"] == 1
    assert retrieved.trace.filters["scoring"] == "lexical"


def test_policy_version_filtering(make_rule, make_case, make_cell, make_kb, retriever):
    rules = [make_rule("r-v1", "state", policy_version="v1")]
    cases = [make_case("c-v1", "state", policy_version="v1")]
    kb = make_kb(rules, cases)

    mismatched = retriever.retrieve(
        kb, make_cell(column="state", policy_version="v2")
    )
    assert not mismatched.rules
    assert not mismatched.cases
    assert mismatched.trace.excluded["rules_other_policy"] == 1
    assert mismatched.trace.excluded["cases_other_policy"] == 1

    matched = retriever.retrieve(
        kb, make_cell(column="state", policy_version="v1")
    )
    assert len(matched.rules) == 1
    assert len(matched.cases) == 1


def test_retrieval_is_deterministic(make_rule, make_case, make_cell, make_kb, retriever):
    kb = make_kb([make_rule("r1", "state")], [make_case("c1", "state")])
    cell = make_cell(column="state")
    first = retriever.retrieve(kb, cell)
    second = retriever.retrieve(kb, cell)
    assert first.trace.model_dump() == second.trace.model_dump()
    assert [item.rule.rule_id for item in first.rules] == [
        item.rule.rule_id for item in second.rules
    ]


def test_embedding_scoring_and_fallback(make_rule, make_cell, make_kb):
    kb = make_kb(rules=[make_rule("r1", "state")])
    cell = make_cell(column="state")

    embedded = KnowledgeRetriever(embed_fn=lambda text: [1.0, 0.0]).retrieve(kb, cell)
    assert embedded.trace.filters["scoring"] == "embedding"
    assert embedded.rules[0].score == 1.0

    def broken_embedder(text):
        raise RuntimeError("embedding service unavailable")

    fallback = KnowledgeRetriever(embed_fn=broken_embedder).retrieve(kb, cell)
    assert fallback.trace.filters["scoring"] == "lexical_fallback"
    assert fallback.rules


def test_duplicate_knowledge_ids_are_rejected(make_rule, make_case):
    rule_row = make_rule("r1").model_dump(mode="json")
    with pytest.raises(KnowledgeError):
        build_inline_knowledge([rule_row, rule_row], [])

    case_row = make_case("c1").model_dump(mode="json")
    with pytest.raises(KnowledgeError):
        build_inline_knowledge([], [case_row, case_row])
