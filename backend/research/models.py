"""Data models for the Phase 1 research engine.

The schemas follow the journal-extension specification:

* DKB rules carry scope, provenance, an optional safe transformation and an
  optional machine-checkable output constraint.
* CL entries are immutable validated corrections.  Retrieval uses an ``active``
  view; entries covered by a promoted rule can be excluded from retrieval but
  are never deleted.
* Decision traces record exactly what evidence and candidates were available
  when a routing decision was made.

Pydantic is used because the rest of the backend already exposes Pydantic
models through FastAPI.  ``protected_namespaces`` is disabled so that natural
field names such as ``model_id`` and ``model_profile`` are allowed.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ResearchModel(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="ignore")


# ---------------------------------------------------------------------------
# Enumerations (kept as literals so JSON stays readable)
# ---------------------------------------------------------------------------

TransformKind = Literal[
    "case_normalization",
    "character_normalization",
    "numeric_transformation",
    "token_mapping",
    "exact_value_mapping",
    "domain_constraint",
]
RuleStatus = Literal["candidate", "active", "disabled", "revoked"]
RuleOrigin = Literal["documentation", "clean_sample", "correction", "manual"]
RuleType = Literal["textual", "executable"]
CaseStatus = Literal["active", "excluded", "superseded"]
ValidationSource = Literal["human", "oracle_simulation"]
RuleApplyStatus = Literal[
    "applied", "not_applicable", "ambiguous", "conflict", "failed"
]
CheckStatus = Literal["pass", "fail", "unknown"]
RuleCheckStatus = Literal["pass", "fail", "unverified"]
EvidenceState = Literal["aligned", "conflicting", "insufficient"]
SupportStatus = Literal["demonstrated", "plausible", "absent"]
SemanticRisk = Literal["none", "numeric_unverified", "conflict", "unknown_text", "unverified"]
ScopeStatus = Literal["pass", "fail", "unknown"]
KnowledgeCondition = Literal["K1", "K2", "K3", "K4", "K5"]
RoutingDecision = Literal["suggest", "review"]
ContextStatus = Literal["in_context", "out_of_context", "unknown"]


# ---------------------------------------------------------------------------
# Knowledge representation
# ---------------------------------------------------------------------------


class TransformSpec(ResearchModel):
    """One operation from the restricted transform language.

    The engine has an explicit registry of ``kind`` values; unknown kinds are
    reported as ``failed`` and are never executed as code.
    """

    kind: TransformKind
    params: Dict[str, Any] = Field(default_factory=dict)


class OutputConstraints(ResearchModel):
    """Machine-checkable constraints on a proposed value.

    A passing constraint is necessary evidence, not proof that a value is the
    correct repair.
    """

    allowed_values: Optional[List[str]] = None
    regex: Optional[str] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    value_type: Optional[Literal["string", "number"]] = None


class Rule(ResearchModel):
    rule_id: str
    column: str
    dataset_scope: Optional[str] = None
    policy_version: Optional[str] = None
    description: str = ""
    rule_type: RuleType = "textual"
    transformation: Optional[TransformSpec] = None
    preconditions: Dict[str, Any] = Field(default_factory=dict)
    context_scope: Dict[str, Any] = Field(default_factory=dict)
    output_constraints: Optional[OutputConstraints] = None
    origin: RuleOrigin = "manual"
    status: RuleStatus = "active"
    applicability_text: str = ""
    exceptions: List[str] = Field(default_factory=list)
    version: int = 1
    support_case_ids: List[str] = Field(default_factory=list)
    provenance: List[Dict[str, Any]] = Field(default_factory=list)
    # Certification is produced by development-set validation elsewhere in the
    # pipeline.  Phase 1 only consumes it; it never invents certification.
    certification: Dict[str, Any] = Field(default_factory=dict)
    check_results: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    approved_by: Optional[str] = None
    approved_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class Case(ResearchModel):
    """One human-validated dirty-to-clean correction."""

    case_id: str
    column: str
    dirty_value: str
    corrected_value: str
    row_context: Dict[str, Any] = Field(default_factory=dict)
    dataset_scope: Optional[str] = None
    policy_version: Optional[str] = None
    validation_source: ValidationSource = "human"
    reviewer_decision: str = "accepted"
    evidence_ids: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    covered_by_rule: Optional[str] = None
    status: CaseStatus = "active"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConfirmedValue(ResearchModel):
    """A reviewer-confirmed correct value, kept separate from CL corrections."""

    confirmation_id: str
    column: str
    value: str
    row_context: Dict[str, Any] = Field(default_factory=dict)
    dataset_scope: Optional[str] = None
    policy_version: Optional[str] = None
    run_id: Optional[str] = None
    cell_id: Optional[str] = None
    reviewer: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)


class Cell(ResearchModel):
    cell_id: str
    column: str
    value: Optional[str] = None
    context: Dict[str, Any] = Field(default_factory=dict)
    dataset: Optional[str] = None
    policy_version: Optional[str] = None
    # Optional per-cell target policy / instruction. It is advisory prompt
    # evidence, not a scoped DKB rule and not a hidden reference answer.
    instruction: Optional[str] = None


# ---------------------------------------------------------------------------
# Phase 2: correction-driven generalization, review persistence, audit
# ---------------------------------------------------------------------------


class PromotionThresholds(ResearchModel):
    """Development-configurable gates for rule promotion."""

    min_support: int = 3
    min_distinct_values: int = 2
    min_validation_applications: int = 3
    min_repair_precision: float = 0.90
    require_clean_value_preservation: bool = True
    require_approval: bool = True
    # Share of groups assigned to discovery; the rest is internal validation.
    discovery_fraction: float = 0.70


CandidateStatus = Literal[
    "candidate", "unverified", "approved", "rejected", "promoted", "deferred"
]
ReviewStatus = Literal[
    "pending", "accepted", "edited", "rejected", "deferred", "confirmed"
]


class ValidationCounterexample(ResearchModel):
    case_id: str
    dirty_value: str
    expected: Optional[str] = None
    actual: Optional[str] = None
    kind: str = "validation_mismatch"
    detail: str = ""


class RuleValidationReport(ResearchModel):
    candidate_id: str
    validation_mode: Literal["grouped_holdout", "scope_revalidation", "naive", "llm_draft"] = (
        "grouped_holdout"
    )
    thresholds: PromotionThresholds = Field(default_factory=PromotionThresholds)
    discovery_case_ids: List[str] = Field(default_factory=list)
    validation_case_ids: List[str] = Field(default_factory=list)
    support: int = 0
    distinct_dirty_values: int = 0
    validation_applications: int = 0
    validation_correct: int = 0
    held_out_precision: Optional[float] = None
    preservation_checked: bool = False
    clean_values_checked: int = 0
    preservation_violations: List[ValidationCounterexample] = Field(
        default_factory=list
    )
    conflicting_rule_ids: List[str] = Field(default_factory=list)
    counterexamples: List[ValidationCounterexample] = Field(default_factory=list)
    gates: Dict[str, bool] = Field(default_factory=dict)
    passed: bool = False
    notes: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class RuleCheckResult(ResearchModel):
    """One lightweight LLM-assisted rule check.

    ``unverified`` means the check could not be performed because relevant
    evidence or a model response was missing; it is never treated as a pass.
    """

    status: RuleCheckStatus = "unverified"
    reason: str = ""
    checked_ids: List[str] = Field(default_factory=list)
    counterexample_ids: List[str] = Field(default_factory=list)
    counterexamples: List[ValidationCounterexample] = Field(default_factory=list)
    conflicting_rule_ids: List[str] = Field(default_factory=list)
    model_id: Optional[str] = None
    prompt_version: str = "unknown"
    checked_at: datetime = Field(default_factory=utc_now)
    details: Dict[str, Any] = Field(default_factory=dict)


class RuleCheckReport(ResearchModel):
    consistency: RuleCheckResult = Field(default_factory=RuleCheckResult)
    preservation: RuleCheckResult = Field(default_factory=RuleCheckResult)
    model_id: Optional[str] = None
    prompt_version: str = "unknown"
    checked_at: datetime = Field(default_factory=utc_now)


class RuleCandidate(ResearchModel):
    candidate_id: str
    proposed_rule: Rule
    status: CandidateStatus = "candidate"
    support_case_ids: List[str] = Field(default_factory=list)
    distinct_dirty_values: int = 0
    validation: Optional[RuleValidationReport] = None
    checks: Optional[RuleCheckReport] = None
    conflicts: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    approved_by: Optional[str] = None
    approved_at: Optional[datetime] = None
    rejection_reason: Optional[str] = None
    deferred_reason: Optional[str] = None
    promoted_rule_id: Optional[str] = None


class ReviewDecision(ResearchModel):
    decision_id: str
    run_id: Optional[str] = None
    cell_id: str
    column: str
    dataset: Optional[str] = None
    dirty_value: Optional[str] = None
    proposed_value: Optional[str] = None
    final_value: Optional[str] = None
    row_context: Dict[str, Any] = Field(default_factory=dict)
    instruction: Optional[str] = None
    status: ReviewStatus = "pending"
    review_reasons: List[str] = Field(default_factory=list)
    violations: List[str] = Field(default_factory=list)
    knowledge_condition: Optional[str] = None
    evidence_state: Optional[EvidenceState] = None
    justification: str = ""
    unsupported: bool = False
    evidence_ids: List[str] = Field(default_factory=list)
    validation_source: Optional[ValidationSource] = None
    reviewer: Optional[str] = None
    note: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AuditEvent(ResearchModel):
    event_id: str
    entity_type: str
    entity_id: str
    action: str
    actor: str = "system"
    payload: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class FeedbackRequest(ResearchModel):
    run_id: Optional[str] = None
    cell_id: str
    dataset: Optional[str] = None
    column: str
    dirty_value: str
    row_context: Dict[str, Any] = Field(default_factory=dict)
    instruction: Optional[str] = None
    proposed_value: Optional[str] = None
    final_value: Optional[str] = None
    decision: Literal["accept", "edit", "reject", "defer", "confirm"]
    validation_source: ValidationSource = "human"
    reviewer: Optional[str] = None
    note: Optional[str] = None
    evidence_ids: List[str] = Field(default_factory=list)
    review_reasons: List[str] = Field(default_factory=list)
    violations: List[str] = Field(default_factory=list)
    knowledge_condition: Optional[str] = None


class FeedbackResponse(ResearchModel):
    review: ReviewDecision
    case: Optional[Case] = None
    confirmed_value: Optional[ConfirmedValue] = None
    counterexample_rule_ids: List[str] = Field(default_factory=list)


class EvolutionDiscoveryRequest(ResearchModel):
    dataset: Optional[str] = None
    use_store: bool = True
    cases: Optional[List[Dict[str, Any]]] = None
    active_rules: Optional[List[Dict[str, Any]]] = None
    thresholds: PromotionThresholds = Field(default_factory=PromotionThresholds)
    clean_values: List[Dict[str, Any]] = Field(default_factory=list)
    validate_candidates: bool = True
    actor: str = "system"


class EvolutionDiscoveryResponse(ResearchModel):
    candidates: List[RuleCandidate] = Field(default_factory=list)
    discovery_case_ids: List[str] = Field(default_factory=list)
    validation_case_ids: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class RuleDraftRequest(ResearchModel):
    """LLM-assisted textual rule drafting, in the style of draft_rules.py."""

    dataset: Optional[str] = None
    column: Optional[str] = None
    source: Literal["corrections", "clean_sample"] = "corrections"
    model_profile: Optional[str] = "local_small"
    max_rules_per_column: int = 5
    max_values_per_column: int = 50
    run_checks: bool = True
    actor: str = "system"


class RuleDraftResponse(ResearchModel):
    dataset: str
    source: str
    model_id: Optional[str] = None
    prompt_version: str = "unknown"
    candidates: List[RuleCandidate] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class CandidateActionRequest(ResearchModel):
    actor: str = "reviewer"
    reason: Optional[str] = None
    acknowledge_check_failure: bool = False


class CandidateEditRequest(ResearchModel):
    actor: str = "reviewer"
    reason: Optional[str] = None
    description: Optional[str] = None
    applicability_text: Optional[str] = None
    exceptions: Optional[List[str]] = None
    model_profile: Optional[str] = "local_small"


class CandidateCheckRequest(ResearchModel):
    actor: str = "reviewer"
    model_profile: Optional[str] = "local_small"


class CleanSampleDraftRequest(ResearchModel):
    dataset: str
    model_profile: Optional[str] = "local_small"
    max_rules_per_column: int = 5
    max_rows: int = 100
    actor: str = "system"


class CandidateApprovalResponse(ResearchModel):
    candidate: RuleCandidate
    rule: Rule
    covered_case_ids: List[str] = Field(default_factory=list)


class ScopeEditRequest(ResearchModel):
    actor: str = "reviewer"
    context_scope: Optional[Dict[str, Any]] = None
    dataset_scope: Optional[str] = None
    policy_version: Optional[str] = None
    note: Optional[str] = None


class RuleLifecycleRequest(ResearchModel):
    actor: str = "reviewer"
    reason: Optional[str] = None


class RuleCreateRequest(ResearchModel):
    """Manual rule creation from the simplified Knowledge page.

    The UI creates textual rules; the same endpoint accepts an executable
    transformation for scripted imports or future UI extensions.
    """

    column: str
    description: str = ""
    dataset: Optional[str] = None
    rule_type: RuleType = "textual"
    transformation: Optional[TransformSpec] = None
    output_constraints: Optional[OutputConstraints] = None
    actor: str = "reviewer"


class CaseCreateRequest(ResearchModel):
    """Manual correction entry for the simplified Knowledge page."""

    column: str
    dirty_value: str = ""
    corrected_value: str
    dataset: Optional[str] = None
    row_context: Dict[str, Any] = Field(default_factory=dict)
    actor: str = "reviewer"


class StoreStats(ResearchModel):
    rules_total: int = 0
    rules_active: int = 0
    rules_disabled: int = 0
    rules_revoked: int = 0
    cases_total: int = 0
    cases_active: int = 0
    cases_covered: int = 0
    confirmed_values: int = 0
    candidates_total: int = 0
    candidates_pending: int = 0
    candidates_promoted: int = 0
    reviews_pending: int = 0
    reviews_total: int = 0
    audit_events: int = 0


class ClearStoreRequest(ResearchModel):
    """Delete stored knowledge rows before uploading a fresh DKB/CL.

    ``dataset`` limits the deletion to one dataset; omit it to clear every
    dataset. Audit history is never deleted.
    """

    dataset: Optional[str] = None
    rules: bool = True
    cases: bool = True
    candidates: bool = False
    confirmed_values: bool = False
    reviews: bool = False
    actor: str = "reviewer"


class ClearStoreResponse(ResearchModel):
    status: str = "success"
    dataset: Optional[str] = None
    deleted: Dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


class RetrievedRule(ResearchModel):
    rule: Rule
    score: float
    text: str


class RetrievedCase(ResearchModel):
    case: Case
    score: float
    text: str
    context_status: ContextStatus = "unknown"


class RetrievalTrace(ResearchModel):
    filters: Dict[str, Any] = Field(default_factory=dict)
    rule_ids: List[str] = Field(default_factory=list)
    case_ids: List[str] = Field(default_factory=list)
    scores: Dict[str, float] = Field(default_factory=dict)
    out_of_context_case_ids: List[str] = Field(default_factory=list)
    excluded: Dict[str, int] = Field(default_factory=dict)


class RetrievedKnowledge(ResearchModel):
    rules: List[RetrievedRule] = Field(default_factory=list)
    cases: List[RetrievedCase] = Field(default_factory=list)
    trace: RetrievalTrace = Field(default_factory=RetrievalTrace)


# ---------------------------------------------------------------------------
# Rule execution and candidates
# ---------------------------------------------------------------------------


class RuleResult(ResearchModel):
    rule_id: str
    status: RuleApplyStatus
    value: Optional[str] = None
    transformation: Optional[TransformSpec] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class RuleExecution(ResearchModel):
    status: RuleApplyStatus
    value: Optional[str] = None
    applied_rule_ids: List[str] = Field(default_factory=list)
    conflicts: List[Dict[str, Any]] = Field(default_factory=list)
    results: List[RuleResult] = Field(default_factory=list)


class Candidate(ResearchModel):
    source: Literal["rule", "case"]
    value: str
    source_ids: List[str] = Field(default_factory=list)
    transformation: Optional[TransformSpec] = None
    score: Optional[float] = None


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


class CheckResult(ResearchModel):
    status: CheckStatus
    detail: str = ""


class ConstraintCheck(ResearchModel):
    rule_id: str
    constraint: str
    status: CheckStatus
    detail: str = ""


class MediationProfile(ResearchModel):
    """Structured result of the journal three-state mediation."""

    state: EvidenceState
    repair: Optional[str] = None
    justification: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    dkb_interpretation: Optional[str] = None
    cl_pattern: Optional[str] = None
    disagreement: Optional[str] = None
    unsupported: bool = False
    model_id: Optional[str] = None
    prompt_version: str = "unknown"
    raw: Dict[str, Any] = Field(default_factory=dict)


class VerificationProfile(ResearchModel):
    candidate: Optional[str] = None
    constraint_checks: List[ConstraintCheck] = Field(default_factory=list)
    # Rule support and case support are independent. A candidate matching the
    # deterministic rule candidate does not imply case support, and vice versa.
    rule_support: SupportStatus = "absent"
    case_support: SupportStatus = "absent"
    semantic_preservation: CheckStatus = "unknown"
    semantic_risk: SemanticRisk = "none"
    scope_check: ScopeStatus = "unknown"
    evidence_ids: List[str] = Field(default_factory=list)
    violations: List[str] = Field(default_factory=list)
    requires_review: bool = True
    review_reasons: List[str] = Field(default_factory=list)
    support_rule_ids: List[str] = Field(default_factory=list)
    support_case_ids: List[str] = Field(default_factory=list)
    applicable_rule_ids: List[str] = Field(default_factory=list)
    in_context_case_ids: List[str] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# LLM adapter records
# ---------------------------------------------------------------------------


class LLMResponse(ResearchModel):
    text: str
    prompt_text: Optional[str] = None
    prompt_version: str = "unknown"
    model_id: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    latency_ms: float = 0.0
    cached: bool = False


class LLMJSONResult(ResearchModel):
    data: Dict[str, Any]
    calls: List[LLMResponse] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Strategy output and decision traces
# ---------------------------------------------------------------------------


class StrategyOutcome(ResearchModel):
    primary: Optional[str] = None
    alternatives: List[str] = Field(default_factory=list)
    routing_decision: RoutingDecision = "review"
    decision_reason: str = ""
    verification: Optional[VerificationProfile] = None
    mediation: Optional[Dict[str, Any]] = None
    mediation_result: Optional[MediationProfile] = None
    llm_calls: List[LLMResponse] = Field(default_factory=list)
    llm_skipped: bool = False
    prompt_version: str = "unknown"
    knowledge_condition: KnowledgeCondition = "K5"
    rule_execution: RuleExecution = Field(
        default_factory=lambda: RuleExecution(status="not_applicable")
    )
    case_candidate: Optional[Candidate] = None
    error: Optional[str] = None


class DecisionTrace(ResearchModel):
    run_id: str
    cell_id: str
    strategy: str
    model_id: Optional[str] = None
    prompt_version: str = "unknown"
    observed_value: Optional[str] = None
    instruction: Optional[str] = None
    proposed_value: Optional[str] = None
    retrieved_rule_ids: List[str] = Field(default_factory=list)
    retrieved_case_ids: List[str] = Field(default_factory=list)
    retrieved_rules: List[Dict[str, Any]] = Field(default_factory=list)
    retrieved_cases: List[Dict[str, Any]] = Field(default_factory=list)
    rule_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    case_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    knowledge_condition: KnowledgeCondition = "K5"
    verification: Optional[VerificationProfile] = None
    mediation: Optional[Dict[str, Any]] = None
    mediation_result: Optional[MediationProfile] = None
    evidence_state: Optional[EvidenceState] = None
    justification: str = ""
    unsupported: bool = False
    routing_decision: RoutingDecision = "review"
    routing_reason: str = ""
    rule_support: SupportStatus = "absent"
    case_support: SupportStatus = "absent"
    semantic_risk: SemanticRisk = "none"
    applicable_rule_ids: List[str] = Field(default_factory=list)
    in_context_case_ids: List[str] = Field(default_factory=list)
    human_or_oracle_feedback: Optional[Dict[str, Any]] = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    token_usage_available: bool = False
    latency_ms: float = 0.0
    llm_call_records: List[LLMResponse] = Field(default_factory=list)
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)


class CellRepairResult(ResearchModel):
    cell_id: str
    column: str
    observed_value: Optional[str] = None
    primary: Optional[str] = None
    # True only when a suggested repair keeps the observed value. A model that
    # echoes the original value while the result still needs review is not
    # unchanged.
    unchanged: bool = False
    alternatives: List[str] = Field(default_factory=list)
    routing_decision: RoutingDecision = "review"
    decision_reason: str = ""
    verification: Optional[VerificationProfile] = None
    mediation_result: Optional[MediationProfile] = None
    evidence_state: Optional[EvidenceState] = None
    justification: str = ""
    unsupported: bool = False
    trace: DecisionTrace
    review_id: Optional[str] = None


# ---------------------------------------------------------------------------
# API requests / responses
# ---------------------------------------------------------------------------


class KnowledgeSpec(ResearchModel):
    dataset: Optional[str] = None
    policy_version: Optional[str] = None
    rules_path: Optional[str] = None
    cases_path: Optional[str] = None
    # Use the persisted SQLite knowledge store instead of JSONL files.
    store: bool = False
    # Inline knowledge is useful for tests and for small demonstrations.  If a
    # field is ``None`` the corresponding file source is used instead.
    rules: Optional[List[Dict[str, Any]]] = None
    cases: Optional[List[Dict[str, Any]]] = None


class ResearchRepairRequest(ResearchModel):
    strategy: Literal[
        "sequential", "parallel", "evidence_parallel", "role_aware", "mediation"
    ] = "mediation"
    cells: List[Cell]
    knowledge: KnowledgeSpec
    top_k_rules: int = 3
    top_k_cases: int = 3
    model_profile: Optional[str] = None
    persist_reviews: bool = True


class ResearchRepairResponse(ResearchModel):
    run_id: str
    strategy: str
    results: List[CellRepairResult]
    trace_file: Optional[str] = None
    notes: List[str] = Field(default_factory=list)


class StrategyInfo(ResearchModel):
    name: str
    requires_llm: bool
    is_default: bool
    description: str


class RuleExecutionRequest(ResearchModel):
    rules: List[Dict[str, Any]]
    value: Optional[str] = None
    context: Dict[str, Any] = Field(default_factory=dict)
    column: Optional[str] = None
    dataset: Optional[str] = None
    policy_version: Optional[str] = None


class RuleExecutionResponse(ResearchModel):
    execution: RuleExecution


class VerifyRequest(ResearchModel):
    cell: Cell
    candidate: str
    rules: List[Dict[str, Any]] = Field(default_factory=list)
    cases: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    top_k_rules: int = 3
    top_k_cases: int = 3


class VerifyResponse(ResearchModel):
    verification: VerificationProfile
    retrieval: RetrievalTrace


class KnowledgeView(ResearchModel):
    dataset: str
    rules: List[Rule]
    cases: List[Case]
    source_files: Dict[str, str] = Field(default_factory=dict)


class TraceView(ResearchModel):
    run_id: str
    traces: List[DecisionTrace]
