"""FastAPI routes for the unified AstraClean-RAG engine.

There is one API surface: repair, knowledge, review, rule candidates and
experiment-facing debug endpoints. The old conference ``/repair``, ``/index``,
``/model`` and ``/domain_kb`` routes have been removed as part of the
simplification; their useful capability is preserved by the strategies and the
JSONL import endpoint.
"""

from __future__ import annotations

import csv
import io
import uuid
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from .bootstrap import bootstrap_rules_from_dataframe
from .drafting import (
    defer_candidate,
    draft_rule_candidates,
    draft_rule_candidates_from_values,
    edit_candidate,
    recheck_candidate,
    recheck_rule_counterexamples,
)

from .knowledge import (
    KnowledgeError,
    KnowledgeRetriever,
    build_inline_knowledge,
    canonical_dataset,
    case_from_row,
    parse_rows,
    rule_from_row,
)
from .llm import LLMConfigurationError, LLMError
from .models import (
    AuditEvent,
    CandidateActionRequest,
    CandidateApprovalResponse,
    CandidateCheckRequest,
    CandidateEditRequest,
    Case,
    CaseCreateRequest,
    ClearStoreRequest,
    ClearStoreResponse,
    ConfirmedValue,
    EvolutionDiscoveryRequest,
    EvolutionDiscoveryResponse,
    FeedbackRequest,
    FeedbackResponse,
    ResearchRepairRequest,
    ResearchRepairResponse,
    ReviewDecision,
    Rule,
    RuleCandidate,
    RuleCreateRequest,
    RuleDraftRequest,
    RuleDraftResponse,
    RuleExecutionRequest,
    RuleExecutionResponse,
    RuleLifecycleRequest,
    ScopeEditRequest,
    StoreStats,
    StrategyInfo,
    TraceView,
    VerifyRequest,
    VerifyResponse,
)
from .evolution import (
    PromotionError,
    approve_candidate,
    classify_review_issue,
    discover_candidates,
    edit_candidate_scope,
    reject_candidate,
    set_rule_status,
    submit_feedback,
)
from .rule_engine import execute_rules
from .service import ResearchRepairService, build_default_service
from .store import ResearchStore
from .strategies import compute_candidate_set, list_strategies
from .verification import RepairVerifier


def create_router(
    service: Optional[ResearchRepairService] = None,
) -> APIRouter:
    """Create the research router, optionally with an injected service."""

    router = APIRouter(prefix="/research", tags=["Research"])

    def get_service() -> ResearchRepairService:
        return service if service is not None else build_default_service()

    @router.get("/strategies", response_model=List[StrategyInfo])
    async def get_strategies() -> List[StrategyInfo]:
        return list_strategies()

    @router.post("/repair", response_model=ResearchRepairResponse)
    async def repair(request: ResearchRepairRequest) -> ResearchRepairResponse:
        try:
            return await get_service().repair(request)
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KnowledgeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/traces/{run_id}", response_model=TraceView)
    async def get_trace(run_id: str) -> TraceView:
        try:
            traces = get_service().trace_store.read(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not traces:
            raise HTTPException(status_code=404, detail="trace run not found")
        return TraceView(run_id=run_id, traces=traces)

    @router.post("/rules/execute", response_model=RuleExecutionResponse)
    async def execute_rule_chain(
        request: RuleExecutionRequest,
    ) -> RuleExecutionResponse:
        try:
            rules = [rule_from_row(row) for row in request.rules]
        except KnowledgeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        execution = execute_rules(
            rules,
            request.value,
            request.context,
            column=request.column,
            dataset=request.dataset,
            policy_version=request.policy_version,
        )
        return RuleExecutionResponse(execution=execution)

    @router.post("/verify", response_model=VerifyResponse)
    async def verify(request: VerifyRequest) -> VerifyResponse:
        try:
            knowledge = build_inline_knowledge(request.rules, request.cases)
        except KnowledgeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        retriever = KnowledgeRetriever()
        retrieved = retriever.retrieve(
            knowledge,
            request.cell,
            top_k_rules=request.top_k_rules,
            top_k_cases=request.top_k_cases,
        )
        candidates = compute_candidate_set(request.cell, retrieved)
        profile = RepairVerifier().verify(
            request.cell,
            request.candidate,
            retrieved,
            evidence_ids=request.evidence_ids,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
        )
        return VerifyResponse(verification=profile, retrieval=retrieved.trace)

    # ------------------------------------------------------------------
    # Phase 2: knowledge evolution, persistence and review queue
    # ------------------------------------------------------------------

    def require_store() -> ResearchStore:
        current = get_service()
        if current.store is None:
            raise HTTPException(
                status_code=503,
                detail="persisted knowledge store is not configured",
            )
        return current.store

    async def read_upload_rows(upload: UploadFile):
        text = (await upload.read()).decode("utf-8")
        suffix = Path(upload.filename or "upload.json").suffix or ".json"
        return parse_rows(text, suffix, upload.filename or "<upload>")

    @router.post(
        "/evolution/discover", response_model=EvolutionDiscoveryResponse
    )
    async def discover_rule_candidates(
        request: EvolutionDiscoveryRequest,
    ) -> EvolutionDiscoveryResponse:
        store = require_store()
        if request.cases is None and not request.use_store:
            raise HTTPException(
                status_code=400,
                detail="provide cases or enable use_store",
            )
        try:
            if request.cases is not None:
                cases = [case_from_row(row) for row in request.cases]
            else:
                cases = store.list_cases(
                    dataset=request.dataset, status="active"
                )
            if request.active_rules is not None:
                active_rules = [
                    rule_from_row(row) for row in request.active_rules
                ]
            else:
                active_rules = store.list_rules(
                    dataset=request.dataset, status="active"
                )
            candidates, discovery_cases, validation_cases, _ = (
                discover_candidates(
                    cases,
                    thresholds=request.thresholds,
                    active_rules=active_rules,
                    clean_values=request.clean_values,
                    validate=request.validate_candidates,
                )
            )
            for candidate in candidates:
                store.save_candidate(
                    candidate, actor=request.actor, action="discover"
                )
            notes = [
                "Candidates are persisted and require explicit approval.",
                "Naive validation mode is an experiment baseline and cannot "
                "be promoted through the approval endpoint.",
            ]
            return EvolutionDiscoveryResponse(
                candidates=candidates,
                discovery_case_ids=[case.case_id for case in discovery_cases],
                validation_case_ids=[
                    case.case_id for case in validation_cases
                ],
                notes=notes,
            )
        except (KnowledgeError, PromotionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/evolution/draft", response_model=RuleDraftResponse)
    async def draft_rules(request: RuleDraftRequest) -> RuleDraftResponse:
        """Draft textual rules with the selected model profile."""

        if not request.dataset:
            raise HTTPException(status_code=400, detail="dataset is required")
        try:
            adapter = get_service().adapter_resolver(request.model_profile)
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        try:
            return await draft_rule_candidates(
                require_store(),
                dataset=canonical_dataset(request.dataset),
                column=request.column,
                source=request.source,
                adapter=adapter,
                max_rules_per_column=request.max_rules_per_column,
                max_values_per_column=request.max_values_per_column,
                run_checks=request.run_checks,
                actor=request.actor,
            )
        except LLMError as exc:
            raise HTTPException(
                status_code=502, detail=f"rule drafting failed: {exc}"
            ) from exc
        except (KnowledgeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/evolution/draft-clean", response_model=RuleDraftResponse)
    async def draft_rules_from_clean_sample(
        dataset: str = Form(...),
        model_profile: str = Form("local_small"),
        max_rules_per_column: int = Form(5),
        max_rows: int = Form(100),
        run_checks: bool = Form(True),
        actor: str = Form("ui-reviewer"),
        file: UploadFile = File(...),
    ) -> RuleDraftResponse:
        """Draft rules from an uploaded clean CSV sample."""

        try:
            adapter = get_service().adapter_resolver(model_profile)
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        text = (await file.read()).decode("utf-8-sig")
        values_by_column: dict[str, List[str]] = defaultdict(list)
        try:
            reader = csv.DictReader(io.StringIO(text))
            for row_index, row in enumerate(reader):
                if row_index >= max(1, max_rows):
                    break
                for column, value in row.items():
                    if column is not None and value is not None:
                        values_by_column[column].append(str(value))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid CSV: {exc}") from exc
        try:
            return await draft_rule_candidates_from_values(
                require_store(),
                dataset=canonical_dataset(dataset),
                values_by_column=dict(values_by_column),
                adapter=adapter,
                max_rules_per_column=max_rules_per_column,
                run_checks=run_checks,
                actor=actor,
            )
        except LLMError as exc:
            raise HTTPException(
                status_code=502, detail=f"rule drafting failed: {exc}"
            ) from exc
        except (KnowledgeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post(
        "/evolution/candidates/{candidate_id}/check",
        response_model=RuleCandidate,
    )
    async def check_rule_candidate(
        candidate_id: str, request: CandidateCheckRequest
    ) -> RuleCandidate:
        try:
            adapter = get_service().adapter_resolver(request.model_profile)
            return await recheck_candidate(
                require_store(),
                candidate_id,
                adapter,
                actor=request.actor,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="candidate not found") from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post(
        "/evolution/candidates/{candidate_id}/edit",
        response_model=RuleCandidate,
    )
    async def edit_rule_candidate(
        candidate_id: str, request: CandidateEditRequest
    ) -> RuleCandidate:
        try:
            adapter = get_service().adapter_resolver(request.model_profile)
            return await edit_candidate(
                require_store(),
                candidate_id,
                description=request.description,
                applicability_text=request.applicability_text,
                exceptions=request.exceptions,
                adapter=adapter,
                actor=request.actor,
                reason=request.reason,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="candidate not found") from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post(
        "/evolution/candidates/{candidate_id}/defer",
        response_model=RuleCandidate,
    )
    async def defer_rule_candidate(
        candidate_id: str, request: CandidateActionRequest
    ) -> RuleCandidate:
        try:
            return defer_candidate(
                require_store(),
                candidate_id,
                actor=request.actor,
                reason=request.reason,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="candidate not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get(
        "/evolution/candidates", response_model=List[RuleCandidate]
    )
    async def list_rule_candidates(
        status: Optional[str] = None,
        dataset: Optional[str] = None,
        column: Optional[str] = None,
    ) -> List[RuleCandidate]:
        return require_store().list_candidates(
            status=status, dataset=dataset, column=column
        )

    @router.get(
        "/evolution/candidates/{candidate_id}", response_model=RuleCandidate
    )
    async def get_rule_candidate(candidate_id: str) -> RuleCandidate:
        candidate = require_store().get_candidate(candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="candidate not found")
        return candidate

    @router.post(
        "/evolution/candidates/{candidate_id}/approve",
        response_model=CandidateApprovalResponse,
    )
    async def approve_rule_candidate(
        candidate_id: str, request: CandidateActionRequest
    ) -> CandidateApprovalResponse:
        try:
            candidate, rule, covered = approve_candidate(
                require_store(),
                candidate_id,
                actor=request.actor,
                reason=request.reason,
                acknowledge_check_failure=request.acknowledge_check_failure,
            )
            return CandidateApprovalResponse(
                candidate=candidate, rule=rule, covered_case_ids=covered
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PromotionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post(
        "/evolution/candidates/{candidate_id}/reject",
        response_model=RuleCandidate,
    )
    async def reject_rule_candidate(
        candidate_id: str, request: CandidateActionRequest
    ) -> RuleCandidate:
        try:
            return reject_candidate(
                require_store(),
                candidate_id,
                actor=request.actor,
                reason=request.reason,
            )
        except PromotionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post(
        "/evolution/candidates/{candidate_id}/edit-scope",
        response_model=RuleCandidate,
    )
    async def edit_rule_candidate_scope(
        candidate_id: str, request: ScopeEditRequest
    ) -> RuleCandidate:
        try:
            return edit_candidate_scope(
                require_store(),
                candidate_id,
                actor=request.actor,
                context_scope=request.context_scope,
                dataset_scope=request.dataset_scope,
                policy_version=request.policy_version,
                note=request.note,
            )
        except PromotionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/store/datasets")
    async def store_datasets():
        store = require_store()
        service = get_service()
        stored = sorted(
            {
                canonical_dataset(rule.dataset_scope)
                for rule in store.list_rules()
                if rule.dataset_scope
            }
            | {
                canonical_dataset(case.dataset_scope)
                for case in store.list_cases()
                if case.dataset_scope
            }
        )
        bundled = []
        root = Path(service.repository.root)
        bundled_names = set()
        if root.exists():
            for pattern in (
                "domain_kb_*.jsonl",
                "domain_kb_*.json",
                "history_log_*.jsonl",
                "history_log_*.json",
                "kb_*.json",
                "kb_*.jsonl",
                "cl_*.json",
                "cl_*.jsonl",
            ):
                for path in root.glob(pattern):
                    name = path.stem
                    for prefix in (
                        "domain_kb_",
                        "history_log_",
                        "kb_",
                        "cl_",
                    ):
                        if name.startswith(prefix):
                            name = name[len(prefix) :]
                            break
                    bundled_names.add(canonical_dataset(name))
        bundled = sorted(bundled_names)
        return {"stored": stored, "bundled": bundled}

    @router.post("/store/import/{dataset}")
    async def import_bundled_knowledge(dataset: str):
        service = get_service()
        try:
            rules, rules_file = service.repository.load_rules(dataset)
            cases, cases_file = service.repository.load_cases(dataset)
        except KnowledgeError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        store = require_store()
        dataset_name = canonical_dataset(dataset)
        for rule in rules:
            rule.dataset_scope = dataset_name
            store.save_rule(rule, actor="system", action="import")
        for case in cases:
            case.dataset_scope = dataset_name
            store.save_case(case, actor="system", action="import")
        return {
            "status": "success",
            "dataset": dataset_name,
            "rules": len(rules),
            "cases": len(cases),
            "rules_file": rules_file.name if rules_file else None,
            "cases_file": cases_file.name if cases_file else None,
        }

    @router.post("/store/bootstrap/{dataset}")
    async def bootstrap_knowledge(
        dataset: str, file: UploadFile = File(...)
    ):
        store = require_store()
        dataset_name = canonical_dataset(dataset)
        try:
            frame = pd.read_csv(io.BytesIO(await file.read()))
            rules = bootstrap_rules_from_dataframe(frame, dataset_name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        for rule in rules:
            store.save_rule(rule, actor="system", action="bootstrap")
        return {
            "status": "success",
            "dataset": dataset_name,
            "rules": len(rules),
            "columns": len(frame.columns),
        }

    @router.post("/store/import-files/{dataset}")
    async def import_knowledge_files(
        dataset: str,
        rules_file: Optional[UploadFile] = File(None),
        cases_file: Optional[UploadFile] = File(None),
    ):
        """Import simple or extended JSON/JSONL files for one dataset.

        A minimal KB row is ``{"id", "attr", "text"}`` and a minimal CL row is
        ``{"id", "attr", "dirty", "clean", "context"}``. Extended rows that
        already use ``Rule`` / ``Case`` fields are accepted as well.
        """

        if rules_file is None and cases_file is None:
            raise HTTPException(
                status_code=400,
                detail="provide rules_file and/or cases_file",
            )
        store = require_store()
        dataset_name = canonical_dataset(dataset)
        rule_count = 0
        case_count = 0
        try:
            if rules_file is not None:
                rows = await read_upload_rows(rules_file)
                rules = [rule_from_row(row) for row in rows]
                for rule in rules:
                    if rule.dataset_scope is None:
                        rule.dataset_scope = dataset_name
                    store.save_rule(rule, actor="system", action="import")
                rule_count = len(rules)
            if cases_file is not None:
                rows = await read_upload_rows(cases_file)
                cases = [case_from_row(row) for row in rows]
                for case in cases:
                    if case.dataset_scope is None:
                        case.dataset_scope = dataset_name
                    store.save_case(case, actor="system", action="import")
                case_count = len(cases)
        except KnowledgeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "status": "success",
            "dataset": dataset_name,
            "rules": rule_count,
            "cases": case_count,
        }

    @router.get("/store/export/rules")
    async def export_simple_rules(
        dataset: Optional[str] = None,
        status: Optional[str] = "active",
    ):
        rules = require_store().list_rules(
            dataset=dataset, status=status
        )
        return [
            {"id": rule.rule_id, "attr": rule.column, "text": rule.description}
            for rule in rules
        ]

    @router.get("/store/export/cases")
    async def export_simple_cases(
        dataset: Optional[str] = None,
        status: Optional[str] = "active",
        include_covered: bool = True,
    ):
        cases = require_store().list_cases(
            dataset=dataset,
            status=status,
            include_covered=include_covered,
        )
        return [
            {
                "id": case.case_id,
                "attr": case.column,
                "dirty": case.dirty_value,
                "clean": case.corrected_value,
                "context": case.row_context,
            }
            for case in cases
        ]

    @router.get("/store/rules", response_model=List[Rule])
    async def list_stored_rules(
        dataset: Optional[str] = None,
        column: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Rule]:
        return require_store().list_rules(
            dataset=dataset, column=column, status=status
        )

    @router.post("/store/rules", response_model=Rule)
    async def create_stored_rule(request: RuleCreateRequest) -> Rule:
        column = request.column.strip()
        description = request.description.strip()
        if not column:
            raise HTTPException(status_code=400, detail="column is required")
        if request.rule_type == "textual" and not description:
            raise HTTPException(
                status_code=400,
                detail="description is required for a textual rule",
            )
        transformation = request.transformation
        if request.rule_type == "executable" and transformation is None:
            raise HTTPException(
                status_code=400,
                detail="an executable rule requires a transformation",
            )
        if request.rule_type == "textual":
            transformation = None
        rule = Rule(
            rule_id=f"manual-rule-{uuid.uuid4().hex[:12]}",
            column=column,
            dataset_scope=(
                canonical_dataset(request.dataset) if request.dataset else None
            ),
            description=description,
            rule_type=request.rule_type,
            transformation=transformation,
            output_constraints=request.output_constraints,
            origin="manual",
            status="active",
        )
        return require_store().save_rule(
            rule, actor=request.actor or "reviewer", action="create"
        )

    @router.get("/store/rules/{rule_id}", response_model=Rule)
    async def get_stored_rule(rule_id: str) -> Rule:
        rule = require_store().get_rule(rule_id)
        if rule is None:
            raise HTTPException(status_code=404, detail="rule not found")
        return rule

    @router.get("/store/cases", response_model=List[Case])
    async def list_stored_cases(
        dataset: Optional[str] = None,
        column: Optional[str] = None,
        status: Optional[str] = None,
        include_covered: bool = True,
        validation_source: Optional[str] = None,
    ) -> List[Case]:
        return require_store().list_cases(
            dataset=dataset,
            column=column,
            status=status,
            include_covered=include_covered,
            validation_source=validation_source,
        )

    @router.post("/store/cases", response_model=Case)
    async def create_stored_case(request: CaseCreateRequest) -> Case:
        column = request.column.strip()
        if not column:
            raise HTTPException(status_code=400, detail="column is required")
        if not request.corrected_value.strip():
            raise HTTPException(
                status_code=400, detail="corrected_value is required"
            )
        case = Case(
            case_id=f"manual-case-{uuid.uuid4().hex[:12]}",
            column=column,
            dirty_value=request.dirty_value,
            corrected_value=request.corrected_value,
            row_context=dict(request.row_context or {}),
            dataset_scope=(
                canonical_dataset(request.dataset) if request.dataset else None
            ),
            validation_source="human",
            reviewer_decision="accepted",
            metadata={"created_from": "knowledge_ui"},
        )
        return require_store().save_case(
            case, actor=request.actor or "reviewer", action="create"
        )

    @router.get("/store/confirmed-values", response_model=List[ConfirmedValue])
    async def list_confirmed_values(
        dataset: Optional[str] = None,
        column: Optional[str] = None,
        status: Optional[str] = "active",
    ) -> List[ConfirmedValue]:
        return require_store().list_confirmed_values(
            dataset=dataset, column=column, status=status
        )

    @router.get("/store/audit", response_model=List[AuditEvent])
    async def list_audit_events(
        entity_type: Optional[str] = None,
        entity_id: Optional[str] = None,
        limit: int = 500,
    ) -> List[AuditEvent]:
        return require_store().list_audit(
            entity_type=entity_type, entity_id=entity_id, limit=limit
        )

    @router.get("/store/stats", response_model=StoreStats)
    async def store_stats() -> StoreStats:
        return require_store().stats()

    @router.post("/store/clear", response_model=ClearStoreResponse)
    async def clear_store_knowledge(
        request: ClearStoreRequest,
    ) -> ClearStoreResponse:
        try:
            deleted = require_store().clear_knowledge(
                dataset=request.dataset,
                rules=request.rules,
                cases=request.cases,
                candidates=request.candidates,
                confirmed_values=request.confirmed_values,
                reviews=request.reviews,
                actor=request.actor,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ClearStoreResponse(dataset=request.dataset, deleted=deleted)

    async def _rule_lifecycle(
        rule_id: str, status: str, request: RuleLifecycleRequest
    ) -> Rule:
        try:
            return set_rule_status(
                require_store(),
                rule_id,
                status,
                actor=request.actor,
                reason=request.reason,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PromotionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post(
        "/store/rules/{rule_id}/recheck-counterexamples", response_model=Rule
    )
    async def recheck_rule_contradictions(
        rule_id: str, request: CandidateCheckRequest
    ) -> Rule:
        try:
            adapter = get_service().adapter_resolver(request.model_profile)
            return await recheck_rule_counterexamples(
                require_store(),
                rule_id,
                adapter,
                actor=request.actor,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="rule not found") from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @router.post("/store/rules/{rule_id}/disable", response_model=Rule)
    async def disable_rule(
        rule_id: str, request: RuleLifecycleRequest
    ) -> Rule:
        return await _rule_lifecycle(rule_id, "disabled", request)

    @router.post("/store/rules/{rule_id}/revoke", response_model=Rule)
    async def revoke_rule(rule_id: str, request: RuleLifecycleRequest) -> Rule:
        return await _rule_lifecycle(rule_id, "revoked", request)

    @router.post("/store/rules/{rule_id}/activate", response_model=Rule)
    async def activate_rule(
        rule_id: str, request: RuleLifecycleRequest
    ) -> Rule:
        return await _rule_lifecycle(rule_id, "active", request)

    @router.post("/feedback", response_model=FeedbackResponse)
    async def reviewer_feedback(request: FeedbackRequest) -> FeedbackResponse:
        try:
            return submit_feedback(require_store(), request)
        except PromotionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/reviews", response_model=List[ReviewDecision])
    async def list_review_queue(
        status: Optional[str] = None,
        issue: Optional[str] = None,
        dataset: Optional[str] = None,
        column: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 500,
    ) -> List[ReviewDecision]:
        reviews = require_store().list_reviews(
            status=status,
            dataset=dataset,
            column=column,
            run_id=run_id,
            limit=limit,
        )
        if issue == "all_pending":
            reviews = [review for review in reviews if review.status == "pending"]
        elif issue is not None:
            reviews = [
                review
                for review in reviews
                if classify_review_issue(review) == issue
            ]
        return reviews

    @router.get("/reviews/{decision_id}", response_model=ReviewDecision)
    async def get_review_decision(decision_id: str) -> ReviewDecision:
        review = require_store().get_review(decision_id)
        if review is None:
            raise HTTPException(status_code=404, detail="review not found")
        return review

    return router


router = create_router()
