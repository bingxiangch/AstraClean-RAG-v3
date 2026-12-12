"""Evaluation methods built on the Phase 1/2 engine.

Methods never invent a model response.  If a method needs an LLM and none is
configured, it returns a review prediction with ``llm_unavailable``; the runner
marks the method blocked rather than treating it as a measured result.
"""

from __future__ import annotations

import json
from typing import Dict, Iterable, List, Optional, Sequence

from ..knowledge import KnowledgeBase, KnowledgeRetriever
from ..llm import LLMAdapter, LLMError
from ..models import Cell, RetrievedKnowledge, StrategyOutcome
from ..rule_engine import best_case_candidate, execute_rules, normalise_column
from ..strategies import (
    ParallelStrategy,
    build_repair_prompt,
    compute_candidate_set,
    get_strategy,
)
from .datasets import BenchmarkCell
from .knowledge_builder import KnowledgePools
from .metrics import Prediction


KNOWLEDGE_METHODS = {
    "llm_only": "none",
    "policy_only": "policy",
    "dkb_only": "prepared_dkb",
    "prepared_dkb_only": "prepared_dkb",
    "acquired_dkb_only": "acquired_dkb",
    "cl_only": "cl",
    "both_direct": "both",
    "full": "both",
    "policy_cl": "policy_cl",
}


def _subset(pools: KnowledgePools, mode: str) -> KnowledgeBase:
    prepared = list(pools.rules)
    acquired = list(getattr(pools, "acquired_rules", []) or [])
    if mode in {"none", "policy"}:
        return KnowledgeBase(rules=[], cases=[])
    if mode in {"dkb", "prepared_dkb", "prepared_dkb_only"}:
        return KnowledgeBase(rules=prepared, cases=[])
    if mode in {"acquired_dkb", "acquired_dkb_only"}:
        return KnowledgeBase(rules=acquired, cases=[])
    if mode == "cl":
        return KnowledgeBase(rules=[], cases=list(pools.cases))
    if mode in {"both", "policy_cl", "full", "prepared_full"}:
        return KnowledgeBase(rules=prepared, cases=list(pools.cases))
    if mode in {"full_acquired", "acquired_full"}:
        return KnowledgeBase(rules=acquired, cases=list(pools.cases))
    raise ValueError(f"unknown knowledge mode: {mode}")


def _as_cell(cell: BenchmarkCell, dataset_name: str) -> Cell:
    return Cell(
        cell_id=cell.cell_id,
        column=cell.column,
        value=cell.dirty_value,
        context=dict(cell.context),
        dataset=dataset_name,
    )


def _prediction(
    *,
    dataset_name: str,
    cell: BenchmarkCell,
    group_id: str,
    primary: Optional[str],
    routing: str,
    score: float,
    strategy: str,
    model: Optional[LLMAdapter],
    knowledge_condition: Optional[str],
    knowledge_config: Optional[str] = None,
    snapshot_id: Optional[str] = None,
    model_profile: Optional[str] = None,
    mediation_state: Optional[str] = None,
    justification: str = "",
    unsupported: bool = False,
    review_reasons: Optional[Sequence[str]] = None,
    violations: Optional[Sequence[str]] = None,
    llm_calls: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    latency_ms: float = 0.0,
    prompt_version: str = "unknown",
    rule_support: str = "absent",
    case_support: str = "absent",
    semantic_risk: str = "none",
    routing_reason: str = "",
    retrieved_rule_ids: Optional[Sequence[str]] = None,
    retrieved_case_ids: Optional[Sequence[str]] = None,
    evidence_ids: Optional[Sequence[str]] = None,
    prompt_texts: Optional[Sequence[str]] = None,
) -> Prediction:
    return Prediction(
        dataset=dataset_name,
        cell_id=cell.cell_id,
        group_id=group_id,
        column=cell.column,
        dirty_value=cell.dirty_value,
        gold_value=cell.clean_value,
        predicted_value=primary,
        routing=routing,
        score=score,
        strategy=strategy,
        model_id=model.model_id if model is not None else None,
        model_profile=model_profile,
        prompt_version=prompt_version,
        knowledge_condition=knowledge_condition,
        knowledge_config=knowledge_config,
        snapshot_id=snapshot_id,
        mediation_state=mediation_state,
        justification=justification,
        unsupported=unsupported,
        rule_support=rule_support,
        case_support=case_support,
        semantic_risk=semantic_risk,
        routing_reason=routing_reason,
        retrieved_rule_ids=list(retrieved_rule_ids or []),
        retrieved_case_ids=list(retrieved_case_ids or []),
        evidence_ids=list(evidence_ids or []),
        prompt_texts=list(prompt_texts or []),
        error_class=cell.error_class,
        review_reasons=list(review_reasons or []),
        violations=list(violations or []),
        llm_calls=llm_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


def _call_usage(calls) -> tuple[int, int, int, float]:
    input_tokens = sum(call.input_tokens or 0 for call in calls)
    output_tokens = sum(call.output_tokens or 0 for call in calls)
    latency = sum(call.latency_ms for call in calls)
    return len(calls), input_tokens, output_tokens, latency


def _outcome_score(outcome: StrategyOutcome) -> float:
    if outcome.mediation_result is not None:
        state = outcome.mediation_result.state
        if state == "aligned":
            return 1.0 if not outcome.mediation_result.unsupported else 0.5
        if state == "insufficient":
            return 0.2
        return 0.0
    if outcome.verification is not None:
        verification = outcome.verification
        score = 0.0
        if not verification.violations:
            score += 0.5
        if verification.case_support == "demonstrated":
            score += 0.3
        elif verification.case_support == "plausible":
            score += 0.1
        if verification.semantic_preservation == "pass":
            score += 0.1
        if verification.scope_check == "pass":
            score += 0.1
        return min(1.0, score)
    if outcome.mediation is not None:
        mode = str(outcome.mediation.get("mode", "")).lower()
        confidence = outcome.mediation.get("confidence")
        base = 1.0 if mode == "aligned" else 0.0
        if isinstance(confidence, (int, float)):
            base = min(1.0, base + 0.1 * float(confidence))
        return base
    return 1.0 if outcome.routing_decision == "suggest" else 0.0


def _support_fields(outcome: StrategyOutcome, retrieved: RetrievedKnowledge, primary):
    verification = outcome.verification
    if verification is not None:
        return {
            "rule_support": verification.rule_support,
            "case_support": verification.case_support,
            "semantic_risk": verification.semantic_risk,
            "evidence_ids": list(verification.evidence_ids),
        }
    rule_candidate = (
        outcome.rule_execution.value
        if outcome.rule_execution.status == "applied"
        else None
    )
    rule_support = (
        "demonstrated"
        if primary is not None and rule_candidate is not None and primary == rule_candidate
        else "absent"
    )
    in_context_ids = {
        item.case.case_id
        for item in retrieved.cases
        if item.context_status == "in_context"
    }
    case_support = "absent"
    if (
        primary is not None
        and outcome.case_candidate is not None
        and primary == outcome.case_candidate.value
        and all(
            case_id in in_context_ids
            for case_id in outcome.case_candidate.source_ids
        )
    ):
        case_support = "demonstrated"
    return {
        "rule_support": rule_support,
        "case_support": case_support,
        "semantic_risk": "unverified",
        "evidence_ids": (
            list(outcome.mediation_result.evidence_ids)
            if outcome.mediation_result is not None
            else []
        ),
    }


def _prompt_texts(calls) -> list:
    return [call.prompt_text for call in calls if call.prompt_text]


class DirectKnowledgeMethod:

    """Information-matched direct prompting with a chosen knowledge subset."""

    def __init__(
        self,
        mode: str,
        *,
        top_k_rules: int = 3,
        top_k_cases: int = 3,
    ):
        if mode not in KNOWLEDGE_METHODS.values():
            raise ValueError(f"unknown direct-prompt mode: {mode}")
        self.mode = mode
        self.top_k_rules = top_k_rules
        self.top_k_cases = top_k_cases

    async def aevaluate(
        self,
        cell: BenchmarkCell,
        pools: KnowledgePools,
        model: Optional[LLMAdapter],
        *,
        dataset_name: str,
        full_knowledge: KnowledgeBase,
        retriever: KnowledgeRetriever,
    ) -> Prediction:
        target = _as_cell(cell, dataset_name)
        full_retrieved = retriever.retrieve(
            full_knowledge,
            target,
            top_k_rules=self.top_k_rules,
            top_k_cases=self.top_k_cases,
        )
        condition = compute_candidate_set(target, full_retrieved).knowledge_condition
        strategy_name = f"direct:{self.mode}"

        if model is None:
            return _prediction(
                dataset_name=dataset_name,
                cell=cell,
                group_id="",
                primary=None,
                routing="review",
                score=0.0,
                strategy=strategy_name,
                model=None,
                knowledge_condition=condition,
                review_reasons=["llm_unavailable"],
            )

        knowledge = _subset(pools, self.mode)
        retrieved = retriever.retrieve(
            knowledge,
            target,
            top_k_rules=self.top_k_rules,
            top_k_cases=self.top_k_cases,
        )
        candidates = compute_candidate_set(target, retrieved)
        prompt = build_repair_prompt(target, retrieved, candidates)
        if self.mode in {"policy", "policy_cl"}:
            policy = pools.policy_text_by_column.get(cell.column, "")
            if policy:
                prompt = "Target representation policy (no retrieval):\n" + policy + "\n\n" + prompt
        try:
            result = await model.generate_json(
                prompt, ["repair"], prompt_version="experiment-direct.v1"
            )
        except LLMError as exc:
            calls = list(exc.calls)
            return _prediction(
                dataset_name=dataset_name,
                cell=cell,
                group_id="",
                primary=None,
                routing="review",
                score=0.0,
                strategy=strategy_name,
                model=model,
                knowledge_condition=condition,
                review_reasons=["llm_error", str(exc)],
                **_usage_kwargs(calls),
            )
        value = result.data.get("repair")
        primary = None if value is None else str(value)
        calls = list(result.calls)
        routing = "suggest" if primary is not None else "review"
        return _prediction(
            dataset_name=dataset_name,
            cell=cell,
            group_id="",
            primary=primary,
            routing=routing,
            score=0.5 if primary is not None else 0.0,
            strategy=strategy_name,
            model=model,
            knowledge_condition=condition,
            review_reasons=[] if primary is not None else ["no_repair"],
            prompt_version="experiment-direct.v1",
            rule_support="absent",
            case_support="absent",
            semantic_risk="unverified",
            routing_reason="direct_suggest" if primary is not None else "direct_no_repair",
            retrieved_rule_ids=[item.rule.rule_id for item in retrieved.rules],
            retrieved_case_ids=[item.case.case_id for item in retrieved.cases],
            prompt_texts=_prompt_texts(calls),
            **_usage_kwargs(calls),
        )


def _usage_kwargs(calls) -> Dict[str, object]:
    count, input_tokens, output_tokens, latency = _call_usage(calls)
    return {
        "llm_calls": count,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency,
    }


class StrategyMethod:
    """Wrap one of the three journal orchestration strategies."""

    def __init__(
        self,
        strategy_name: str,
        *,
        knowledge_mode: str = "both",
        top_k_rules: int = 3,
        top_k_cases: int = 3,
    ):
        self.strategy_name = strategy_name
        self.strategy = get_strategy(strategy_name)
        self.knowledge_mode = knowledge_mode
        self.top_k_rules = top_k_rules
        self.top_k_cases = top_k_cases

    async def aevaluate(
        self,
        cell: BenchmarkCell,
        pools: KnowledgePools,
        model: Optional[LLMAdapter],
        *,
        dataset_name: str,
        full_knowledge: KnowledgeBase,
        retriever: KnowledgeRetriever,
    ) -> Prediction:
        target = _as_cell(cell, dataset_name)
        full_retrieved = retriever.retrieve(
            full_knowledge,
            target,
            top_k_rules=self.top_k_rules,
            top_k_cases=self.top_k_cases,
        )
        condition = compute_candidate_set(target, full_retrieved).knowledge_condition
        if model is None and self.strategy.requires_llm:
            return _prediction(
                dataset_name=dataset_name,
                cell=cell,
                group_id="",
                primary=None,
                routing="review",
                score=0.0,
                strategy=self.strategy_name,
                model=None,
                knowledge_condition=condition,
                review_reasons=["llm_unavailable"],
            )
        knowledge = _subset(pools, self.knowledge_mode)
        retrieved = retriever.retrieve(
            knowledge,
            target,
            top_k_rules=self.top_k_rules,
            top_k_cases=self.top_k_cases,
        )
        outcome = await self.strategy.process(target, retrieved, model)
        verification = outcome.verification
        mediation = outcome.mediation_result
        primary = outcome.primary
        routing = outcome.routing_decision
        score = _outcome_score(outcome)
        review_reasons = (
            verification.review_reasons
            if verification is not None
            else [outcome.decision_reason]
        )
        if (
            primary is not None
            and target.value is not None
            and str(primary) == str(target.value)
        ):
            # The paper counts unchanged responses as abstentions: an echoed
            # dirty value is neither a changed-value suggestion nor an accept.
            primary = None
            routing = "review"
            score = 0.0
            review_reasons = ["unchanged_value"]
        return _prediction(
            dataset_name=dataset_name,
            cell=cell,
            group_id="",
            primary=primary,
            routing=routing,
            score=score,
            strategy=self.strategy_name,
            model=model,
            knowledge_condition=condition,
            knowledge_config=self.knowledge_mode,
            mediation_state=mediation.state if mediation is not None else None,
            justification=mediation.justification if mediation is not None else outcome.decision_reason,
            unsupported=bool(mediation.unsupported) if mediation is not None else False,
            review_reasons=review_reasons,
            violations=(
                verification.violations if verification is not None else []
            ),
            prompt_version=outcome.prompt_version,
            routing_reason=outcome.decision_reason,
            retrieved_rule_ids=[item.rule.rule_id for item in retrieved.rules],
            retrieved_case_ids=[item.case.case_id for item in retrieved.cases],
            prompt_texts=_prompt_texts(outcome.llm_calls),
            **_support_fields(outcome, retrieved, outcome.primary),
            **_usage_kwargs(outcome.llm_calls),
        )


class ParallelGenericVerificationMethod(StrategyMethod):
    """Conference parallel mediator plus a generic second LLM check."""

    def __init__(self, *, top_k_rules: int = 3, top_k_cases: int = 3):
        super().__init__(
            "parallel", top_k_rules=top_k_rules, top_k_cases=top_k_cases
        )

    async def aevaluate(self, *args, **kwargs) -> Prediction:
        prediction = await super().aevaluate(*args, **kwargs)
        cell = args[0] if args else kwargs["cell"]
        pools = args[1] if len(args) > 1 else kwargs["pools"]
        model = args[2] if len(args) > 2 else kwargs["model"]
        dataset_name = kwargs["dataset_name"]
        retriever = kwargs["retriever"]
        if model is None or prediction.predicted_value is None:
            return prediction
        target = _as_cell(cell, dataset_name)
        knowledge = KnowledgeBase(
            rules=list(pools.rules), cases=list(pools.cases)
        )
        retrieved = retriever.retrieve(
            knowledge,
            target,
            top_k_rules=self.top_k_rules,
            top_k_cases=self.top_k_cases,
        )
        prompt = (
            "Check whether the proposed repair is supported by the evidence.\n"
            f"Column: {cell.column}\nDirty value: {cell.dirty_value}\n"
            f"Proposed repair: {prediction.predicted_value}\n"
            "Rules:\n"
            + "\n".join(
                f"- {item.rule.rule_id}: {item.rule.description}"
                for item in retrieved.rules
            )
            + "\nCases:\n"
            + "\n".join(
                f"- {item.case.case_id}: '{item.case.dirty_value}' -> "
                f"'{item.case.corrected_value}'"
                for item in retrieved.cases
            )
            + '\nReturn STRICT JSON: {"decision": "accept" or "review"}'
        )
        try:
            result = await model.generate_json(
                prompt, ["decision"], prompt_version="experiment-generic-check.v1"
            )
        except LLMError as exc:
            prediction.routing = "review"
            prediction.review_reasons.append("generic_check_error")
            prediction.prompt_texts.extend(_prompt_texts(list(exc.calls)))
            usage = _usage_kwargs(list(exc.calls))
            prediction.llm_calls += usage["llm_calls"]
            prediction.input_tokens += usage["input_tokens"]
            prediction.output_tokens += usage["output_tokens"]
            prediction.latency_ms += usage["latency_ms"]
            return prediction
        decision = str(result.data.get("decision", "")).lower()
        prediction.routing = "suggest" if decision == "accept" else "review"
        prediction.score = 0.8 if decision == "accept" else 0.2
        if decision != "accept":
            prediction.review_reasons.append("generic_check_review")
        prediction.prompt_texts.extend(_prompt_texts(result.calls))
        usage = _usage_kwargs(result.calls)
        prediction.llm_calls += usage["llm_calls"]
        prediction.input_tokens += usage["input_tokens"]
        prediction.output_tokens += usage["output_tokens"]
        prediction.latency_ms += usage["latency_ms"]
        return prediction


class RulesOnlyMethod:
    """Deterministic rule execution; used for offline promotion audits."""

    def __init__(self, rules: Sequence = None):
        self.rules = list(rules) if rules is not None else None

    def evaluate(
        self,
        cell: BenchmarkCell,
        pools: KnowledgePools,
        *,
        dataset_name: str,
        full_knowledge: KnowledgeBase,
        retriever: KnowledgeRetriever,
        rules: Optional[Sequence] = None,
        cases: Optional[Sequence] = None,
    ) -> Prediction:
        target = _as_cell(cell, dataset_name)
        full_retrieved = retriever.retrieve(full_knowledge, target)
        condition = compute_candidate_set(target, full_retrieved).knowledge_condition
        active_rules = list(rules if rules is not None else self.rules or pools.rules)
        active_rules = [
            rule
            for rule in active_rules
            if normalise_column(rule.column) == normalise_column(target.column)
        ]
        execution = execute_rules(
            active_rules,
            target.value,
            target.context,
            column=target.column,
            dataset=target.dataset,
        )
        applied = execution.status == "applied" and execution.value is not None
        return _prediction(
            dataset_name=dataset_name,
            cell=cell,
            group_id="",
            primary=execution.value if applied else None,
            routing="suggest" if applied else "review",
            score=1.0 if applied else 0.0,
            strategy="rules_only",
            model=None,
            knowledge_condition=condition,
            review_reasons=[] if applied else ["no_rule_applied"],
        )


class CaseAdaptationOnlyMethod:
    """Deterministic CBR reuse without an LLM."""

    def evaluate(
        self,
        cell: BenchmarkCell,
        pools: KnowledgePools,
        *,
        dataset_name: str,
        full_knowledge: KnowledgeBase,
        retriever: KnowledgeRetriever,
        rules: Optional[Sequence] = None,
        cases: Optional[Sequence] = None,
    ) -> Prediction:
        target = _as_cell(cell, dataset_name)
        knowledge = KnowledgeBase(
            rules=[], cases=list(cases if cases is not None else pools.cases)
        )
        retrieved = retriever.retrieve(knowledge, target, top_k_rules=0)
        full_retrieved = retriever.retrieve(full_knowledge, target)
        condition = compute_candidate_set(target, full_retrieved).knowledge_condition
        candidate = best_case_candidate(
            retrieved.cases, target.value, target.context
        )
        return _prediction(
            dataset_name=dataset_name,
            cell=cell,
            group_id="",
            primary=candidate.value if candidate is not None else None,
            routing="suggest" if candidate is not None else "review",
            score=candidate.score if candidate is not None and candidate.score else (0.5 if candidate else 0.0),
            strategy="case_adaptation_only",
            model=None,
            knowledge_condition=condition,
            review_reasons=[] if candidate is not None else ["no_case_candidate"],
        )


class HybridDeterministicMethod:
    """No-LLM CBR baseline: rule execution first, case adaptation fallback."""

    def evaluate(
        self,
        cell: BenchmarkCell,
        pools: KnowledgePools,
        *,
        dataset_name: str,
        full_knowledge: KnowledgeBase,
        retriever: KnowledgeRetriever,
        rules: Optional[Sequence] = None,
        cases: Optional[Sequence] = None,
    ) -> Prediction:
        target = _as_cell(cell, dataset_name)
        full_retrieved = retriever.retrieve(full_knowledge, target)
        condition = compute_candidate_set(target, full_retrieved).knowledge_condition
        active_rules = [
            rule
            for rule in (rules if rules is not None else pools.rules)
            if normalise_column(rule.column) == normalise_column(target.column)
        ]
        execution = execute_rules(
            active_rules,
            target.value,
            target.context,
            column=target.column,
            dataset=target.dataset,
        )
        if execution.status == "applied" and execution.value is not None:
            return _prediction(
                dataset_name=dataset_name,
                cell=cell,
                group_id="",
                primary=execution.value,
                routing="suggest",
                score=1.0,
                strategy="hybrid_deterministic:rule",
                model=None,
                knowledge_condition=condition,
            )
        case_knowledge = KnowledgeBase(
            rules=[], cases=list(cases if cases is not None else pools.cases)
        )
        retrieved = retriever.retrieve(case_knowledge, target, top_k_rules=0)
        candidate = best_case_candidate(
            retrieved.cases, target.value, target.context
        )
        return _prediction(
            dataset_name=dataset_name,
            cell=cell,
            group_id="",
            primary=candidate.value if candidate is not None else None,
            routing="suggest" if candidate is not None else "review",
            score=0.6 if candidate is not None else 0.0,
            strategy="hybrid_deterministic:case",
            model=None,
            knowledge_condition=condition,
            review_reasons=[] if candidate is not None else ["no_rule_or_case"],
        )


__all__ = [
    "CaseAdaptationOnlyMethod",
    "DirectKnowledgeMethod",
    "HybridDeterministicMethod",
    "KNOWLEDGE_METHODS",
    "ParallelGenericVerificationMethod",
    "RulesOnlyMethod",
    "StrategyMethod",
]
