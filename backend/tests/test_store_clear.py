import pytest

from research.models import Case, Rule
from research.store import ResearchStore


def _rule(rule_id: str, dataset: str) -> Rule:
    return Rule(
        rule_id=rule_id,
        column="road",
        dataset_scope=dataset,
        description="Street types are written in full.",
        status="active",
    )


def _case(case_id: str, dataset: str) -> Case:
    return Case(
        case_id=case_id,
        column="road",
        dirty_value="Ave",
        corrected_value="Avenue",
        dataset_scope=dataset,
    )


def test_clear_knowledge_is_dataset_scoped_and_audited(tmp_path):
    store = ResearchStore(tmp_path / "research.db")
    store.save_rule(_rule("r1", "a"))
    store.save_rule(_rule("r2", "b"))
    store.save_case(_case("c1", "a"))
    store.save_case(_case("c2", "b"))

    deleted = store.clear_knowledge(dataset="a")

    assert deleted["rules"] == 1
    assert deleted["cases"] == 1
    assert [rule.rule_id for rule in store.list_rules(dataset="a")] == []
    assert [rule.rule_id for rule in store.list_rules(dataset="b")] == ["r2"]
    assert [case.case_id for case in store.list_cases(dataset="a")] == []
    assert [case.case_id for case in store.list_cases(dataset="b")] == ["c2"]
    stats = store.stats()
    assert stats.rules_total == 1
    assert stats.cases_total == 1
    audit = store.list_audit(entity_type="store", entity_id="a")
    assert any(event.action == "clear_knowledge" for event in audit)


def test_clear_knowledge_can_clear_every_dataset_and_rejects_empty_selection(tmp_path):
    store = ResearchStore(tmp_path / "research.db")
    store.save_rule(_rule("r1", "a"))
    store.save_rule(_rule("r2", "b"))

    deleted = store.clear_knowledge()

    assert deleted["rules"] == 2
    assert store.list_rules() == []

    with pytest.raises(ValueError):
        store.clear_knowledge(rules=False, cases=False)
