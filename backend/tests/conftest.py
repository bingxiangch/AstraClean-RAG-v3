"""Shared pytest fixtures for the Phase 1 research engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from research.knowledge import KnowledgeBase, KnowledgeRetriever  # noqa: E402
from research.models import Case, Cell, Rule  # noqa: E402
from research.store import ResearchStore  # noqa: E402


@pytest.fixture
def store(tmp_path):
    return ResearchStore(tmp_path / "research.db")


@pytest.fixture
def make_rule():
    def _make(rule_id: str = "r1", column: str = "state", **overrides) -> Rule:
        overrides.setdefault("description", "")
        return Rule(rule_id=rule_id, column=column, **overrides)

    return _make


@pytest.fixture
def make_case():
    def _make(
        case_id: str = "c1",
        column: str = "state",
        dirty_value: str = "al",
        corrected_value: str = "AL",
        **overrides,
    ) -> Case:
        return Case(
            case_id=case_id,
            column=column,
            dirty_value=dirty_value,
            corrected_value=corrected_value,
            **overrides,
        )

    return _make


@pytest.fixture
def make_cell():
    def _make(
        cell_id: str = "cell1",
        column: str = "state",
        value: str = "al",
        context=None,
        dataset=None,
        policy_version=None,
    ) -> Cell:
        return Cell(
            cell_id=cell_id,
            column=column,
            value=value,
            context=context or {},
            dataset=dataset,
            policy_version=policy_version,
        )

    return _make


@pytest.fixture
def make_kb():
    def _make(rules=(), cases=()) -> KnowledgeBase:
        return KnowledgeBase(rules=list(rules), cases=list(cases))

    return _make


@pytest.fixture
def retriever():
    return KnowledgeRetriever()
