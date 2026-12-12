"""Service layer that composes knowledge loading, retrieval and strategies.

The service is intentionally independent of the conference ``core`` package so
that Phase 1 tests do not require Qdrant or a sentence-transformer model.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional
from uuid import uuid4

from .knowledge import (
    KnowledgeBase,
    KnowledgeError,
    KnowledgeRepository,
    KnowledgeRetriever,
    case_from_row,
    make_sentence_transformer_embedder,
    rule_from_row,
    validate_unique_ids,
)
from .llm import LLMAdapter, LLMConfigurationError, resolve_adapter_from_env
from .models import (
    Cell,
    CellRepairResult,
    DecisionTrace,
    KnowledgeSpec,
    LLMResponse,
    ResearchRepairRequest,
    ResearchRepairResponse,
    RetrievedKnowledge,
    StrategyOutcome,
)
from .evolution import enqueue_pending_review
from .store import ResearchStore
from .rule_engine import rule_applies_to_cell
from .strategies import get_strategy
from .traces import TraceStore
from .verification import RepairVerifier

AdapterResolver = Callable[[Optional[str]], LLMAdapter]


def default_knowledge_dir() -> Path:
    """Resolve the knowledge directory without assuming a working directory."""

    env = os.getenv("KNOWLEDGE_DIR")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "testdata" / "knowledge_base",
        Path("../testdata/knowledge_base"),
        Path("testdata/knowledge_base"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def default_trace_dir() -> Path:
    env = os.getenv("TRACE_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "traces"


def default_db_path() -> Path:
    env = os.getenv("RESEARCH_DB")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "research.db"


class ResearchRepairService:
    def __init__(
        self,
        *,
        repository: KnowledgeRepository,
        retriever: KnowledgeRetriever,
        trace_store: TraceStore,
        adapter_resolver: AdapterResolver = resolve_adapter_from_env,
        verifier: Optional[RepairVerifier] = None,
        store: Optional[ResearchStore] = None,
    ):
        self.repository = repository
        self.retriever = retriever
        self.trace_store = trace_store
        self.adapter_resolver = adapter_resolver
        self.verifier = verifier or RepairVerifier()
        self.store = store

    def load_knowledge(self, spec: KnowledgeSpec) -> KnowledgeBase:
        """Resolve inline, persisted and file-backed sources independently."""

        source_files: Dict[str, str] = {}
        if spec.rules is not None:
            rules = [rule_from_row(row) for row in spec.rules]
        elif spec.store:
            if self.store is None:
                raise KnowledgeError("the persisted knowledge store is not configured")
            rules = self.store.list_rules(dataset=spec.dataset, status="active")
            source_files["rules"] = "store"
        else:
            rules, rules_path = self.repository.load_rules(
                spec.dataset, spec.rules_path
            )
            if rules_path is not None:
                source_files["rules"] = str(rules_path)

        if spec.cases is not None:
            cases = [case_from_row(row) for row in spec.cases]
        elif spec.store:
            if self.store is None:
                raise KnowledgeError("the persisted knowledge store is not configured")
            cases = self.store.list_cases(
                dataset=spec.dataset, status="active"
            )
            source_files["cases"] = "store"
        else:
            cases, cases_path = self.repository.load_cases(
                spec.dataset, spec.cases_path
            )
            if cases_path is not None:
                source_files["cases"] = str(cases_path)

        if not rules and not cases:
            raise KnowledgeError(
                "no rules or cases were supplied; provide inline knowledge, a "
                "dataset name, or file paths"
            )
        return validate_unique_ids(
            KnowledgeBase(rules=rules, cases=cases, source_files=source_files)
        )

    async def repair(self, request: ResearchRepairRequest) -> ResearchRepairResponse:
        if not request.cells:
            raise ValueError("at least one cell is required")
        strategy = get_strategy(request.strategy)
        knowledge = self.load_knowledge(request.knowledge)

        try:
            adapter: Optional[LLMAdapter] = self.adapter_resolver(
                request.model_profile
            )
        except LLMConfigurationError:
            if strategy.requires_llm:
                raise
            adapter = None

        run_id = uuid4().hex
        results: List[CellRepairResult] = []
        traces: List[DecisionTrace] = []

        for original_cell in request.cells:
            cell = original_cell.model_copy(
                update={
                    "dataset": original_cell.dataset
                    or request.knowledge.dataset,
                    "policy_version": original_cell.policy_version
                    or request.knowledge.policy_version,
                }
            )
            retrieved = self.retriever.retrieve(
                knowledge,
                cell,
                top_k_rules=request.top_k_rules,
                top_k_cases=request.top_k_cases,
            )
            outcome = await strategy.process(cell, retrieved, adapter)
            trace = self._build_trace(
                run_id=run_id,
                cell=cell,
                strategy_name=request.strategy,
                adapter=adapter,
                knowledge=retrieved,
                outcome=outcome,
            )
            traces.append(trace)
            review_id: Optional[str] = None
            if (
                self.store is not None
                and request.persist_reviews
                and outcome.routing_decision == "review"
            ):
                review = enqueue_pending_review(
                    self.store, run_id=run_id, cell=cell, outcome=outcome
                )
                review_id = review.decision_id
            results.append(
                CellRepairResult(
                    cell_id=cell.cell_id,
                    column=cell.column,
                    observed_value=cell.value,
                    primary=outcome.primary,
                    unchanged=bool(
                        outcome.primary is not None
                        and cell.value is not None
                        and str(outcome.primary) == str(cell.value)
                        and outcome.routing_decision == "suggest"
                        and not (
                            outcome.verification is not None
                            and outcome.verification.violations
                        )
                    ),
                    alternatives=outcome.alternatives,
                    routing_decision=outcome.routing_decision,
                    decision_reason=outcome.decision_reason,
                    verification=outcome.verification,
                    mediation_result=outcome.mediation_result,
                    evidence_state=(
                        outcome.mediation_result.state
                        if outcome.mediation_result is not None
                        else None
                    ),
                    justification=(
                        outcome.mediation_result.justification
                        if outcome.mediation_result is not None
                        else outcome.decision_reason
                    ),
                    unsupported=(
                        outcome.mediation_result.unsupported
                        if outcome.mediation_result is not None
                        else False
                    ),
                    trace=trace,
                    review_id=review_id,
                )
            )

        trace_path = self.trace_store.write(run_id, traces)
        return ResearchRepairResponse(
            run_id=run_id,
            strategy=request.strategy,
            results=results,
            trace_file=trace_path.name,
            notes=[
                "Verification profiles are evidence summaries, not calibrated "
                "probabilities.",
                "Traces contain the evidence and candidates available at "
                "decision time.",
            ],
        )

    @staticmethod
    def _build_trace(
        *,
        run_id: str,
        cell: Cell,
        strategy_name: str,
        adapter: Optional[LLMAdapter],
        knowledge: RetrievedKnowledge,
        outcome: StrategyOutcome,
    ) -> DecisionTrace:
        calls: List[LLMResponse] = list(outcome.llm_calls)
        input_tokens = 0
        output_tokens = 0
        token_usage_available = False
        for call in calls:
            if call.input_tokens is not None:
                input_tokens += call.input_tokens
                token_usage_available = True
            if call.output_tokens is not None:
                output_tokens += call.output_tokens
                token_usage_available = True

        rule_candidates: List[Dict[str, object]] = []
        if outcome.rule_execution.status == "applied":
            rule_candidates.append(
                {
                    "source": "rule",
                    "value": outcome.rule_execution.value,
                    "rule_ids": list(outcome.rule_execution.applied_rule_ids),
                }
            )
        elif outcome.rule_execution.status == "conflict":
            rule_candidates.append(
                {
                    "source": "rule",
                    "value": None,
                    "status": "conflict",
                    "conflicts": list(outcome.rule_execution.conflicts),
                }
            )

        case_candidates: List[Dict[str, object]] = []
        if outcome.case_candidate is not None:
            case_candidates.append(
                {
                    "source": "case",
                    "value": outcome.case_candidate.value,
                    "case_ids": list(outcome.case_candidate.source_ids),
                    "transformation": outcome.case_candidate.transformation.model_dump(
                        mode="json"
                    )
                    if outcome.case_candidate.transformation is not None
                    else None,
                }
            )

        verification = outcome.verification
        if verification is not None:
            rule_support = verification.rule_support
            case_support = verification.case_support
            semantic_risk = verification.semantic_risk
            applicable_rule_ids = list(verification.applicable_rule_ids)
            in_context_case_ids = list(verification.in_context_case_ids)
        else:
            applicable_rule_ids = [
                item.rule.rule_id
                for item in knowledge.rules
                if rule_applies_to_cell(item.rule, cell)
            ]
            in_context_case_ids = [
                item.case.case_id
                for item in knowledge.cases
                if item.context_status == "in_context"
            ]
            rule_candidate = (
                outcome.rule_execution.value
                if outcome.rule_execution.status == "applied"
                else None
            )
            rule_support = (
                "demonstrated"
                if outcome.primary is not None
                and rule_candidate is not None
                and outcome.primary == rule_candidate
                else "absent"
            )
            case_support = "absent"
            if (
                outcome.primary is not None
                and outcome.case_candidate is not None
                and outcome.primary == outcome.case_candidate.value
                and all(
                    case_id in in_context_case_ids
                    for case_id in outcome.case_candidate.source_ids
                )
            ):
                case_support = "demonstrated"
            semantic_risk = "unverified"

        return DecisionTrace(
            run_id=run_id,
            cell_id=cell.cell_id,
            strategy=strategy_name,
            model_id=adapter.model_id if adapter is not None else None,
            prompt_version=outcome.prompt_version,
            observed_value=cell.value,
            instruction=cell.instruction,
            proposed_value=outcome.primary,
            retrieved_rule_ids=list(knowledge.trace.rule_ids),
            retrieved_case_ids=list(knowledge.trace.case_ids),
            retrieved_rules=[
                {
                    "rule_id": item.rule.rule_id,
                    "column": item.rule.column,
                    "dataset_scope": item.rule.dataset_scope,
                    "description": item.rule.description,
                    "rule_type": item.rule.rule_type,
                    "status": item.rule.status,
                    "transformation": (
                        item.rule.transformation.model_dump(mode="json")
                        if item.rule.transformation is not None
                        else None
                    ),
                    "score": item.score,
                }
                for item in knowledge.rules
            ],
            retrieved_cases=[
                {
                    "case_id": item.case.case_id,
                    "column": item.case.column,
                    "dataset_scope": item.case.dataset_scope,
                    "dirty_value": item.case.dirty_value,
                    "corrected_value": item.case.corrected_value,
                    "validation_source": item.case.validation_source,
                    "score": item.score,
                    "context_status": item.context_status,
                }
                for item in knowledge.cases
            ],
            rule_candidates=rule_candidates,
            case_candidates=case_candidates,
            knowledge_condition=outcome.knowledge_condition,
            verification=verification,
            mediation=outcome.mediation,
            mediation_result=outcome.mediation_result,
            evidence_state=(
                outcome.mediation_result.state
                if outcome.mediation_result is not None
                else None
            ),
            justification=(
                outcome.mediation_result.justification
                if outcome.mediation_result is not None
                else outcome.decision_reason
            ),
            unsupported=(
                outcome.mediation_result.unsupported
                if outcome.mediation_result is not None
                else False
            ),
            routing_decision=outcome.routing_decision,
            routing_reason=outcome.decision_reason,
            rule_support=rule_support,
            case_support=case_support,
            semantic_risk=semantic_risk,
            applicable_rule_ids=applicable_rule_ids,
            in_context_case_ids=in_context_case_ids,
            human_or_oracle_feedback=None,
            llm_calls=len(calls),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            token_usage_available=token_usage_available,
            latency_ms=round(sum(call.latency_ms for call in calls), 3),
            llm_call_records=calls,
            error=outcome.error,
        )


@lru_cache(maxsize=1)
def build_default_service() -> ResearchRepairService:
    """Build the process-wide default service lazily (on the first request)."""

    retriever = KnowledgeRetriever()
    embeddings_enabled = os.getenv("RESEARCH_EMBEDDINGS", "1").strip().lower()
    if embeddings_enabled not in {"0", "false", "no", "off"}:
        try:
            retriever = KnowledgeRetriever(_default_embedder())
        except Exception:
            # The trace records ``scoring: lexical`` when the embedder is not
            # available, so the fallback is visible rather than silent.
            retriever = KnowledgeRetriever()
    return ResearchRepairService(
        repository=KnowledgeRepository(default_knowledge_dir()),
        retriever=retriever,
        trace_store=TraceStore(default_trace_dir()),
        adapter_resolver=resolve_adapter_from_env,
        store=ResearchStore(default_db_path()),
    )


def _default_embedder():
    """Load the sentence-transformer used by the single retrieval engine."""

    return make_sentence_transformer_embedder()


__all__ = [
    "ResearchRepairService",
    "build_default_service",
    "default_db_path",
    "default_knowledge_dir",
    "default_trace_dir",
]
