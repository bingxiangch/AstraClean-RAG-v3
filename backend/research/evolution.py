"""Correction-driven knowledge generalization and reviewer feedback.

This module implements the Phase 2 CL -> DKB workflow:

1. discover recurring safe transformations from validated corrections;
2. split correction groups into discovery and internal-validation partitions;
3. validate candidates on held-out corrections and clean values;
4. persist candidates and validation reports;
5. approve, reject, edit scope, promote, disable and revoke rules;
6. persist human/oracle reviewer feedback and maintain a review queue;
7. register counterexamples against promoted rules and auto-disable unsafe
   rules.

All decisions are appended to the SQLite audit history.  The module never
invents validation statistics and never converts an exact dirty->clean map into
a general rule.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import (
    Case,
    Cell,
    ConfirmedValue,
    FeedbackRequest,
    FeedbackResponse,
    PromotionThresholds,
    ReviewDecision,
    Rule,
    RuleCandidate,
    RuleValidationReport,
    StrategyOutcome,
    ValidationCounterexample,
    utc_now,
)
from .rule_engine import (
    apply_transformation,
    infer_transformations,
    normalise_column,
    normalise_dataset,
    rule_applies,
)
from .store import ResearchStore


class PromotionError(ValueError):
    """A candidate cannot be promoted or a lifecycle action is invalid."""


# ---------------------------------------------------------------------------
# Pattern discovery
# ---------------------------------------------------------------------------


def _signal(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def transformation_signature(spec) -> Tuple[str, str]:
    params = {
        key: value for key, value in (spec.params or {}).items() if value is not None
    }
    return spec.kind, _signal(params)


def describe_transformation(spec) -> str:
    params = spec.params or {}
    if spec.kind == "case_normalization":
        return f"Normalize the column to {params.get('mode', 'lower')} case."
    if spec.kind == "character_normalization":
        removed = params.get("remove") or []
        return (
            "Remove the characters "
            + (", ".join(repr(char) for char in removed) if removed else "(none)")
            + " and normalize whitespace."
        )
    if spec.kind == "numeric_transformation":
        pieces = []
        if params.get("scale") is not None:
            pieces.append(f"scale by {params['scale']}")
        if params.get("offset") is not None:
            pieces.append(f"add {params['offset']}")
        if params.get("decimals") is not None:
            pieces.append(f"format with {params['decimals']} decimals")
        if params.get("zero_pad") is not None:
            pieces.append(f"zero-pad to width {params['zero_pad']}")
        if params.get("input_unit"):
            pieces.append(f"strip the {params['input_unit']!r} unit")
        if params.get("output_unit"):
            pieces.append(f"append the {params['output_unit']!r} unit")
        return "Numeric normalization: " + (", ".join(pieces) or "parse the number") + "."
    if spec.kind == "token_mapping":
        mapping = params.get("mapping") or {}
        return "Replace whole tokens: " + ", ".join(
            f"{source!r} -> {target!r}" for source, target in mapping.items()
        )
    if spec.kind == "exact_value_mapping":
        return "Exact value mapping (not promoted as a general rule)."
    if spec.kind == "domain_constraint":
        allowed = params.get("allowed_values") or []
        return "Values must belong to the allowed domain: " + ", ".join(
            repr(value) for value in allowed[:8]
        )
    return f"Transformation {spec.kind}."


def case_group_key(case: Case) -> str:
    """Group corrections by entity where available, otherwise by dirty value."""

    metadata = case.metadata or {}
    for key in ("entity_id", "group_id", "entity", "row_id"):
        if metadata.get(key) is not None:
            return f"entity:{metadata[key]}"
    context = case.row_context or {}
    for key in ("entity_id", "group_id", "entity", "row_id", "id"):
        if context.get(key) is not None:
            return f"entity:{context[key]}"
    return (
        f"dirty:{normalise_dataset(case.dataset_scope)}:"
        f"{normalise_column(case.column)}:"
        f"{str(case.dirty_value).strip().casefold()}"
    )


def split_cases(
    cases: Sequence[Case],
    *,
    discovery_fraction: float = 0.70,
    seed: str = "phase2",
) -> Tuple[List[Case], List[Case], Dict[str, str]]:
    """Group-disjoint discovery/validation split.

    A correction group (all entries sharing an entity or dirty value) is never
    split across partitions.  The split is deterministic for a given seed.
    """

    fraction = min(0.9, max(0.1, float(discovery_fraction)))
    bucket_cache: Dict[str, str] = {}
    discovery: List[Case] = []
    validation: List[Case] = []
    assignments: Dict[str, str] = {}
    for case in cases:
        group = case_group_key(case)
        if group not in bucket_cache:
            digest = hashlib.sha256(f"{seed}|{group}".encode("utf-8")).digest()
            fraction_value = int.from_bytes(digest[:8], "big") / 2**64
            bucket_cache[group] = (
                "discovery" if fraction_value < fraction else "validation"
            )
        assignment = bucket_cache[group]
        assignments[case.case_id] = assignment
        if assignment == "discovery":
            discovery.append(case)
        else:
            validation.append(case)
    return discovery, validation, assignments


def _common_context(cases: Sequence[Case]) -> Dict[str, Any]:
    """Intersection of stable, non-entity context keys across support cases."""

    if not cases:
        return {}
    ignored = {"entity_id", "group_id", "entity", "row_id", "id"}
    common: Dict[str, Any] = {}
    for key, value in (cases[0].row_context or {}).items():
        if key in ignored:
            continue
        normalized = str(value).strip().casefold()
        if all(
            key in (case.row_context or {})
            and str(case.row_context[key]).strip().casefold() == normalized
            for case in cases[1:]
        ):
            common[key] = value
    return common


def _common_scope(cases: Sequence[Case]) -> Tuple[Optional[str], Optional[str]]:
    datasets = {normalise_dataset(case.dataset_scope) for case in cases}
    policies = {str(case.policy_version or "") for case in cases}
    dataset = cases[0].dataset_scope if len(datasets) == 1 else None
    policy = cases[0].policy_version if len(policies) == 1 else None
    return dataset, policy


def _scope_matches_optional(value: Optional[str], expected: Optional[str]) -> bool:
    return expected is None or normalise_dataset(value) == normalise_dataset(expected)


def _policy_matches_optional(value: Optional[str], expected: Optional[str]) -> bool:
    return expected is None or (value or "") == (expected or "")


def _candidate_id(rule_id: str, signature: Tuple[str, str]) -> str:
    payload = f"{rule_id}|{signature[0]}|{signature[1]}"
    return "cand-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _rule_id(spec, column: str, dataset: Optional[str], policy: Optional[str], context: Dict[str, Any]) -> str:
    signature = transformation_signature(spec)
    payload = _signal(
        {
            "kind": signature[0],
            "params": json.loads(signature[1]),
            "column": normalise_column(column),
            "dataset": normalise_dataset(dataset),
            "policy": policy or "",
            "context": {key: str(value).casefold() for key, value in context.items()},
        }
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    slug = normalise_column(column)[:24] or "rule"
    return f"promoted-{slug}-{digest}"


def _build_candidate(
    spec,
    cases: Sequence[Case],
    thresholds: PromotionThresholds,
) -> RuleCandidate:
    support_ids = sorted({case.case_id for case in cases})
    distinct_values = sorted(
        {str(case.dirty_value).strip().casefold() for case in cases}
    )
    dataset, policy = _common_scope(cases)
    context_scope = _common_context(cases)
    column = cases[0].column
    rule_id = _rule_id(spec, column, dataset, policy, context_scope)
    rule = Rule(
        rule_id=rule_id,
        column=column,
        dataset_scope=dataset,
        policy_version=policy,
        description=describe_transformation(spec),
        rule_type="executable",
        transformation=spec,
        context_scope=context_scope,
        origin="correction",
        status="candidate",
        provenance=[
            {"case_id": case_id, "source": "correction_log"} for case_id in support_ids
        ],
        metadata={
            "support_count": len(support_ids),
            "distinct_dirty_values": len(distinct_values),
            "discovery_seed": "phase2",
        },
    )
    return RuleCandidate(
        candidate_id=_candidate_id(rule_id, transformation_signature(spec)),
        proposed_rule=rule,
        status="candidate",
        support_case_ids=support_ids,
        distinct_dirty_values=len(distinct_values),
        validation=None,
    )


def _validation_cell(case: Case) -> Cell:
    return Cell(
        cell_id=case.case_id,
        column=case.column,
        value=case.dirty_value,
        context=case.row_context or {},
        dataset=case.dataset_scope,
        policy_version=case.policy_version,
    )


def _clean_value_entries(
    validation_cases: Sequence[Case],
    clean_values: Sequence[Dict[str, Any]],
) -> List[Tuple[str, Optional[str], Optional[str], Dict[str, Any]]]:
    entries: List[Tuple[str, Optional[str], Optional[str], Dict[str, Any]]] = []
    for case in validation_cases:
        entries.append(
            (
                case.corrected_value,
                case.dataset_scope,
                case.column,
                case.row_context or {},
            )
        )
    for row in clean_values:
        if not isinstance(row, dict) or "value" not in row:
            continue
        entries.append(
            (
                str(row["value"]),
                row.get("dataset"),
                row.get("column"),
                row.get("context") or {},
            )
        )
    return entries


def validate_candidate(
    candidate: RuleCandidate,
    cases: Sequence[Case],
    *,
    thresholds: PromotionThresholds,
    validation_cases: Optional[Sequence[Case]] = None,
    active_rules: Optional[Sequence[Rule]] = None,
    clean_values: Optional[Sequence[Dict[str, Any]]] = None,
    validate: bool = True,
    validation_mode: str = "grouped_holdout",
) -> RuleCandidate:
    """Independently validate a candidate on held-out correction groups.

    ``validation_cases`` must not include any case used to discover the
    candidate.  The validation report stores counterexamples and every gate, so
    a candidate with too few applications is ``unverified`` rather than
    silently treated as perfectly precise.
    """

    rule = candidate.proposed_rule
    transform = rule.transformation
    if transform is None:
        raise PromotionError("candidate has no executable transformation")
    validation_cases = list(validation_cases or [])
    active_rules = list(active_rules or [])
    clean_values = list(clean_values or [])

    if not validate:
        support = len(candidate.support_case_ids)
        distinct = candidate.distinct_dirty_values
        gates = {
            "min_support": support >= thresholds.min_support,
            "min_distinct_values": distinct >= thresholds.min_distinct_values,
        }
        report = RuleValidationReport(
            candidate_id=candidate.candidate_id,
            validation_mode="naive",
            thresholds=thresholds,
            discovery_case_ids=sorted(candidate.support_case_ids),
            support=support,
            distinct_dirty_values=distinct,
            gates=gates,
            passed=all(gates.values()),
            notes=[
                "Naive promotion: independent validation was deliberately "
                "disabled for this experiment baseline."
            ],
        )
        candidate.validation = report
        candidate.conflicts = []
        candidate.status = "candidate" if report.passed else "unverified"  # type: ignore[assignment]
        return candidate

    applications = 0
    correct = 0
    counterexamples: List[ValidationCounterexample] = []

    for case in validation_cases:
        if case.status != "active":
            continue
        if normalise_column(case.column) != normalise_column(rule.column):
            continue
        if not rule_applies(
            rule,
            column=case.column,
            dataset=case.dataset_scope,
            policy_version=case.policy_version,
            value=case.dirty_value,
            context=case.row_context or {},
            require_active=False,
        ):
            continue
        result = apply_transformation(
            transform, case.dirty_value, case.row_context or {}, rule_id=rule.rule_id
        )
        if result.status != "applied":
            continue
        applications += 1
        if result.value == case.corrected_value:
            correct += 1
        else:
            counterexamples.append(
                ValidationCounterexample(
                    case_id=case.case_id,
                    dirty_value=case.dirty_value,
                    expected=case.corrected_value,
                    actual=result.value,
                    kind="validation_mismatch",
                    detail="held-out correction disagrees with the candidate",
                )
            )

    precision = correct / applications if applications else None
    preservation_violations: List[ValidationCounterexample] = []
    clean_values_checked = 0
    entries = _clean_value_entries(validation_cases, clean_values)
    for value, dataset, column, context in entries:
        if column is not None and normalise_column(column) != normalise_column(rule.column):
            continue
        if not rule_applies(
            rule,
            column=column,
            dataset=dataset,
            policy_version=None,
            value=value,
            context=context,
            require_active=False,
        ):
            continue
        clean_values_checked += 1
        result = apply_transformation(transform, value, context, rule_id=rule.rule_id)
        if result.status == "applied" and result.value != value:
            preservation_violations.append(
                ValidationCounterexample(
                    case_id="",
                    dirty_value=value,
                    expected=value,
                    actual=result.value,
                    kind="clean_value_changed",
                    detail="candidate changed a validated clean value",
                )
            )
    preservation_checked = clean_values_checked > 0

    conflicts: List[str] = []
    for active in active_rules:
        if active.rule_id == rule.rule_id or active.status != "active":
            continue
        if normalise_column(active.column) != normalise_column(rule.column):
            continue
        if not (
            _scope_matches_optional(
                active.dataset_scope, rule.dataset_scope
            )
            or _scope_matches_optional(
                rule.dataset_scope, active.dataset_scope
            )
        ):
            continue
        if not (
            _policy_matches_optional(active.policy_version, rule.policy_version)
            or _policy_matches_optional(rule.policy_version, active.policy_version)
        ):
            continue
        if active.transformation is not None and transformation_signature(
            active.transformation
        ) == transformation_signature(transform):
            conflicts.append(active.rule_id)
            continue
        if active.transformation is None:
            continue
        for case in validation_cases:
            if not rule_applies(
                active,
                column=case.column,
                dataset=case.dataset_scope,
                policy_version=case.policy_version,
                value=case.dirty_value,
                context=case.row_context or {},
            ):
                continue
            if not rule_applies(
                rule,
                column=case.column,
                dataset=case.dataset_scope,
                policy_version=case.policy_version,
                value=case.dirty_value,
                context=case.row_context or {},
                require_active=False,
            ):
                continue
            left = apply_transformation(
                active.transformation, case.dirty_value, case.row_context or {}, rule_id=active.rule_id
            )
            right = apply_transformation(
                transform, case.dirty_value, case.row_context or {}, rule_id=rule.rule_id
            )
            if (
                left.status == "applied"
                and right.status == "applied"
                and left.value != right.value
            ):
                conflicts.append(active.rule_id)
                break

    support = len(candidate.support_case_ids)
    distinct = candidate.distinct_dirty_values
    gates = {
        "min_support": support >= thresholds.min_support,
        "min_distinct_values": distinct >= thresholds.min_distinct_values,
        "min_validation_applications": applications
        >= thresholds.min_validation_applications,
        "min_repair_precision": precision is not None
        and precision >= thresholds.min_repair_precision,
        "clean_value_preservation": (
            preservation_checked and not preservation_violations
            if thresholds.require_clean_value_preservation
            else True
        ),
        "no_rule_conflicts": not conflicts,
    }
    notes: List[str] = []
    if applications == 0:
        notes.append(
            "No independent validation applications: precision is unknown, "
            "not perfect."
        )
    if not preservation_checked:
        notes.append("No clean values were available for a preservation check.")
    if conflicts:
        notes.append("Candidate conflicts with active rule(s): " + ", ".join(sorted(set(conflicts))))
    passed = validate and all(gates.values())
    status = "unverified" if validate and applications == 0 else "candidate"
    report = RuleValidationReport(
        candidate_id=candidate.candidate_id,
        validation_mode=validation_mode,  # type: ignore[arg-type]
        thresholds=thresholds,
        discovery_case_ids=sorted(candidate.support_case_ids),
        validation_case_ids=sorted({case.case_id for case in validation_cases}),
        support=support,
        distinct_dirty_values=distinct,
        validation_applications=applications,
        validation_correct=correct,
        held_out_precision=precision,
        preservation_checked=preservation_checked,
        clean_values_checked=clean_values_checked,
        preservation_violations=preservation_violations,
        conflicting_rule_ids=sorted(set(conflicts)),
        counterexamples=counterexamples,
        gates=gates,
        passed=passed,
        notes=notes,
    )
    candidate.validation = report
    candidate.conflicts = sorted(set(conflicts))
    candidate.status = status  # type: ignore[assignment]
    return candidate


def discover_candidates(
    cases: Sequence[Case],
    *,
    thresholds: Optional[PromotionThresholds] = None,
    active_rules: Optional[Sequence[Rule]] = None,
    clean_values: Optional[Sequence[Dict[str, Any]]] = None,
    validate: bool = True,
    split_override: Optional[Dict[str, str]] = None,
    seed: str = "phase2",
) -> Tuple[List[RuleCandidate], List[Case], List[Case], Dict[str, str]]:
    """Discover recurring safe transformations and validate each candidate."""

    thresholds = thresholds or PromotionThresholds()
    active_cases = [case for case in cases if case.status == "active"]
    if split_override is not None:
        discovery_cases = [
            case
            for case in active_cases
            if split_override.get(case.case_id) == "discovery"
        ]
        validation_cases = [
            case
            for case in active_cases
            if split_override.get(case.case_id) == "validation"
        ]
        assignments = dict(split_override)
    else:
        discovery_cases, validation_cases, assignments = split_cases(
            active_cases,
            discovery_fraction=thresholds.discovery_fraction,
            seed=seed,
        )

    groups: Dict[Tuple[str, str, str, str], List[Tuple[Any, Case]]] = defaultdict(list)
    for case in discovery_cases:
        for spec in infer_transformations(case.dirty_value, case.corrected_value):
            if spec.kind == "exact_value_mapping":
                continue
            signature = transformation_signature(spec)
            group_key = (
                signature[0],
                signature[1],
                normalise_column(case.column),
                normalise_dataset(case.dataset_scope),
            )
            groups[group_key].append((spec, case))

    candidates: List[RuleCandidate] = []
    for group in groups.values():
        spec = group[0][0]
        unique_cases: Dict[str, Case] = {
            case.case_id: case for _spec, case in group
        }
        candidate = _build_candidate(
            spec, list(unique_cases.values()), thresholds
        )
        # Validation cases must match the candidate's column, dataset and
        # policy scope; rule_applies enforces the rest.
        relevant_validation = [
            case
            for case in validation_cases
            if normalise_column(case.column)
            == normalise_column(candidate.proposed_rule.column)
            and _scope_matches_optional(
                case.dataset_scope, candidate.proposed_rule.dataset_scope
            )
            and _policy_matches_optional(
                case.policy_version, candidate.proposed_rule.policy_version
            )
        ]
        candidate = validate_candidate(
            candidate,
            active_cases,
            thresholds=thresholds,
            validation_cases=relevant_validation,
            active_rules=active_rules,
            clean_values=clean_values,
            validate=validate,
        )
        candidates.append(candidate)
    candidates.sort(key=lambda item: (item.proposed_rule.column, item.candidate_id))
    return candidates, discovery_cases, validation_cases, assignments


# ---------------------------------------------------------------------------
# Approval and lifecycle
# ---------------------------------------------------------------------------


def _covered_case_ids(
    store: ResearchStore, rule: Rule, cases: Sequence[Case]
) -> List[str]:
    covered: List[str] = []
    for case in cases:
        if case.status != "active" or case.covered_by_rule is not None:
            continue
        if normalise_column(case.column) != normalise_column(rule.column):
            continue
        if not rule_applies(
            rule,
            column=case.column,
            dataset=case.dataset_scope,
            policy_version=case.policy_version,
            value=case.dirty_value,
            context=case.row_context or {},
        ):
            continue
        result = apply_transformation(
            rule.transformation, case.dirty_value, case.row_context or {}, rule_id=rule.rule_id
        )
        if result.status == "applied" and result.value == case.corrected_value:
            covered.append(case.case_id)
    return covered


def approve_candidate(
    store: ResearchStore,
    candidate_id: str,
    *,
    actor: str = "reviewer",
    reason: Optional[str] = None,
    acknowledge_check_failure: bool = False,
) -> Tuple[RuleCandidate, Rule, List[str]]:
    """Promote a validated or reviewer-approved candidate into the active DKB."""

    candidate = store.get_candidate(candidate_id)
    if candidate is None:
        raise PromotionError(f"candidate not found: {candidate_id}")
    if candidate.status == "promoted":
        raise PromotionError("candidate has already been promoted")
    if candidate.status == "rejected":
        raise PromotionError("candidate has been rejected")

    # Journal promotion path: LLM drafting plus consistency/preservation
    # checks.  The reviewer remains responsible for the decision.
    if candidate.checks is not None:
        checks = candidate.checks
        failed = [
            name
            for name, check in (
                ("consistency", checks.consistency),
                ("preservation", checks.preservation),
            )
            if check.status == "fail"
        ]
        if failed and not acknowledge_check_failure:
            raise PromotionError(
                "candidate has failed checks: " + ", ".join(failed)
            )
        if failed and not (reason or "").strip():
            raise PromotionError(
                "an explicit reason is required to override failed checks"
            )
        rule = candidate.proposed_rule.model_copy(deep=True)
        if store.get_rule(rule.rule_id) is not None:
            raise PromotionError(
                f"a rule with id {rule.rule_id} already exists; refusing to overwrite"
            )
        rule.status = "active"
        rule.version = max(1, int(rule.version or 1))
        rule.approved_by = actor
        rule.approved_at = utc_now()
        rule.support_case_ids = list(candidate.support_case_ids)
        rule.check_results = checks.model_dump(mode="json")
        rule.metadata = dict(rule.metadata or {})
        rule.metadata["support_count"] = len(candidate.support_case_ids)
        rule.metadata["candidate_id"] = candidate.candidate_id
        rule.metadata.setdefault("source_type", "correction_log")
        rule.certification = {
            "certified": False,
            "validation_source": "llm_promoted",
            "consistency": checks.consistency.status,
            "preservation": checks.preservation.status,
            "approved_by": actor,
            "approved_at": utc_now().isoformat(),
            "approval_reason": reason or "",
        }
        store.save_rule(rule, actor=actor, action="promote")
        candidate.status = "promoted"
        candidate.promoted_rule_id = rule.rule_id
        candidate.approved_by = actor
        candidate.approved_at = utc_now()
        store.save_candidate(candidate, actor=actor, action="approve")
        store.audit(
            "candidate",
            candidate.candidate_id,
            "promotion_complete",
            actor=actor,
            payload={
                "rule_id": rule.rule_id,
                "reason": reason or "",
                "check_override": bool(failed),
            },
        )
        return candidate, rule, []

    report = candidate.validation
    is_llm_draft = bool(
        report is not None and report.validation_mode == "llm_draft"
    )
    if report is None or (not is_llm_draft and not report.passed):
        raise PromotionError(
            "candidate has not passed independent validation; "
            "it cannot be promoted"
        )
    if (
        not is_llm_draft
        and report.validation_mode not in {"grouped_holdout", "scope_revalidation"}
    ):
        raise PromotionError(
            "only independently validated candidates may be promoted"
        )
    if (
        not is_llm_draft
        and report.thresholds.require_approval
        and report.passed is not True
    ):
        raise PromotionError("approval gate is required but validation did not pass")

    rule = candidate.proposed_rule.model_copy(deep=True)
    if store.get_rule(rule.rule_id) is not None:
        raise PromotionError(
            f"a rule with id {rule.rule_id} already exists; refusing to overwrite"
        )
    rule.status = "active"
    rule.updated_at = utc_now()
    if is_llm_draft:
        # A textual draft has been reviewed and approved, but it has not been
        # independently validated and must never be presented as certified.
        rule.certification = {
            "certified": False,
            "validation_source": "llm_draft",
            "approved_by": actor,
            "approved_at": utc_now().isoformat(),
            "approval_reason": reason or "",
        }
        rule.metadata = dict(rule.metadata or {})
        rule.metadata["support_count"] = report.support
        rule.metadata["candidate_id"] = candidate.candidate_id
        rule.provenance = list(rule.provenance) + [
            {"case_id": case_id, "source": "llm_draft_support"}
            for case_id in report.discovery_case_ids
        ]
    else:
        rule.certification = {
            "certified": bool(
                report.held_out_precision is not None
                and report.held_out_precision >= 0.95
                and report.preservation_checked
                and not report.preservation_violations
            ),
            "repair_precision": report.held_out_precision,
            "clean_value_preservation": bool(
                report.preservation_checked and not report.preservation_violations
            ),
            "validation_source": "grouped_holdout",
            "validation_case_ids": list(report.validation_case_ids),
            "validation_applications": report.validation_applications,
            "approved_by": actor,
            "approved_at": utc_now().isoformat(),
            "approval_reason": reason or "",
        }
        rule.metadata = dict(rule.metadata or {})
        rule.metadata["support_count"] = report.support
        rule.metadata["candidate_id"] = candidate.candidate_id
        rule.provenance = list(rule.provenance) + [
            {"case_id": case_id, "source": "independent_validation"}
            for case_id in report.validation_case_ids
        ]
    store.save_rule(rule, actor=actor, action="promote")

    all_cases = store.list_cases(
        dataset=rule.dataset_scope, column=rule.column
    )
    covered = _covered_case_ids(store, rule, all_cases)
    store.mark_cases_covered(covered, rule.rule_id, actor=actor)

    candidate.status = "promoted"
    candidate.promoted_rule_id = rule.rule_id
    candidate.approved_by = actor
    candidate.approved_at = utc_now()
    store.save_candidate(candidate, actor=actor, action="approve")

    store.audit(
        "candidate",
        candidate.candidate_id,
        "promotion_complete",
        actor=actor,
        payload={
            "rule_id": rule.rule_id,
            "covered_case_ids": covered,
            "reason": reason or "",
        },
    )
    return candidate, rule, covered


def reject_candidate(
    store: ResearchStore,
    candidate_id: str,
    *,
    actor: str = "reviewer",
    reason: Optional[str] = None,
) -> RuleCandidate:
    candidate = store.get_candidate(candidate_id)
    if candidate is None:
        raise PromotionError(f"candidate not found: {candidate_id}")
    if candidate.status == "promoted":
        raise PromotionError("promoted candidates cannot be rejected")
    candidate.status = "rejected"
    candidate.rejection_reason = reason or ""
    store.save_candidate(candidate, actor=actor, action="reject")
    return candidate


def edit_candidate_scope(
    store: ResearchStore,
    candidate_id: str,
    *,
    actor: str = "reviewer",
    context_scope: Optional[Dict[str, Any]] = None,
    dataset_scope: Optional[str] = None,
    policy_version: Optional[str] = None,
    note: Optional[str] = None,
) -> RuleCandidate:
    candidate = store.get_candidate(candidate_id)
    if candidate is None:
        raise PromotionError(f"candidate not found: {candidate_id}")
    if candidate.status in {"promoted", "rejected", "approved"}:
        raise PromotionError(
            "only candidate/unverified rules can have their scope edited"
        )
    rule = candidate.proposed_rule
    if context_scope is not None:
        rule.context_scope = dict(context_scope)
    if dataset_scope is not None:
        rule.dataset_scope = dataset_scope
    if policy_version is not None:
        rule.policy_version = policy_version
    rule.updated_at = utc_now()
    all_cases = store.list_cases()
    active_rules = store.list_rules(status="active")
    validation_cases = [
        case
        for case in all_cases
        if normalise_column(case.column) == normalise_column(rule.column)
        and normalise_dataset(case.dataset_scope) == normalise_dataset(rule.dataset_scope)
        and (case.policy_version or "") == (rule.policy_version or "")
    ]
    # Revalidation uses all matching corrections; the original discovery
    # provenance is retained in the report.  Only cases that were not used as
    # support are treated as held-out applications.
    support_ids = set(candidate.support_case_ids)
    validation_cases = [
        case for case in validation_cases if case.case_id not in support_ids
    ]
    candidate = validate_candidate(
        candidate,
        all_cases,
        thresholds=(
            candidate.validation.thresholds
            if candidate.validation is not None
            else PromotionThresholds()
        ),
        validation_cases=validation_cases,
        active_rules=active_rules,
        clean_values=[],
        validate=True,
        validation_mode="scope_revalidation",
    )
    store.save_candidate(candidate, actor=actor, action="edit_scope")
    store.audit(
        "candidate",
        candidate_id,
        "scope_edit",
        actor=actor,
        payload={"note": note or "", "scope": rule.context_scope},
    )
    return candidate


def set_rule_status(
    store: ResearchStore,
    rule_id: str,
    status: str,
    *,
    actor: str = "reviewer",
    reason: Optional[str] = None,
) -> Rule:
    if status not in {"active", "disabled", "revoked"}:
        raise PromotionError(f"invalid rule status: {status}")
    rule = store.get_rule(rule_id)
    if rule is None:
        raise PromotionError(f"rule not found: {rule_id}")
    if rule.status == status:
        return rule
    if rule.status == "revoked" and status != "revoked":
        raise PromotionError("revoked rules cannot be reactivated")
    rule.status = status  # type: ignore[assignment]
    store.save_rule(rule, actor=actor, action=f"status:{status}")
    if status in {"disabled", "revoked"}:
        store.unmark_cases_covered(rule_id, actor=actor)
    elif status == "active":
        all_cases = store.list_cases(dataset=rule.dataset_scope, column=rule.column)
        covered = _covered_case_ids(store, rule, all_cases)
        store.mark_cases_covered(covered, rule_id, actor=actor)
    store.audit(
        "rule",
        rule_id,
        f"lifecycle:{status}",
        actor=actor,
        payload={"reason": reason or ""},
    )
    return rule


def register_counterexample(
    store: ResearchStore,
    rule: Rule,
    case: Case,
    *,
    actor: str = "system",
) -> Tuple[bool, bool]:
    """Record a validated correction that contradicts an active rule.

    Returns ``(counterexample_added, rule_auto_disabled)``.
    """

    if rule.status != "active" or rule.transformation is None:
        return False, False
    if normalise_column(case.column) != normalise_column(rule.column):
        return False, False
    if not rule_applies(
        rule,
        column=case.column,
        dataset=case.dataset_scope,
        policy_version=case.policy_version,
        value=case.dirty_value,
        context=case.row_context or {},
    ):
        return False, False
    result = apply_transformation(
        rule.transformation, case.dirty_value, case.row_context or {}, rule_id=rule.rule_id
    )
    if result.status != "applied" or result.value == case.corrected_value:
        return False, False

    metadata = dict(rule.metadata or {})
    counterexamples = list(metadata.get("counterexamples") or [])
    counterexamples.append(
        {
            "case_id": case.case_id,
            "dirty_value": case.dirty_value,
            "expected": case.corrected_value,
            "actual": result.value,
            "validation_source": case.validation_source,
            "created_at": utc_now().isoformat(),
        }
    )
    metadata["counterexamples"] = counterexamples
    rule.metadata = metadata
    support_count = int(metadata.get("support_count") or len(rule.provenance) or 1)
    auto_disabled = False
    if len(counterexamples) >= 3 and len(counterexamples) > 0.2 * support_count:
        rule.status = "disabled"
        rule.metadata["disabled_reason"] = (
            f"{len(counterexamples)} counterexamples exceed 20% of support "
            f"({support_count})"
        )
        auto_disabled = True
    store.save_rule(rule, actor=actor, action="counterexample")
    if auto_disabled:
        store.unmark_cases_covered(rule.rule_id, actor=actor)
        store.audit(
            "rule",
            rule.rule_id,
            "auto_disabled",
            actor=actor,
            payload={"counterexamples": counterexamples},
        )
    return True, auto_disabled


# ---------------------------------------------------------------------------
# Reviewer feedback / review queue
# ---------------------------------------------------------------------------


def enqueue_pending_review(
    store: ResearchStore,
    *,
    run_id: str,
    cell: Cell,
    outcome: StrategyOutcome,
    actor: str = "system",
) -> ReviewDecision:
    verification = outcome.verification
    review = store.find_pending_review(run_id, cell.cell_id)
    if review is not None:
        return review
    review = ReviewDecision(
        decision_id=uuid.uuid4().hex,
        run_id=run_id,
        cell_id=cell.cell_id,
        column=cell.column,
        dataset=cell.dataset,
        dirty_value=cell.value,
        proposed_value=outcome.primary,
        final_value=None,
        row_context=dict(cell.context or {}),
        instruction=cell.instruction,
        status="pending",
        review_reasons=list(verification.review_reasons) if verification else [],
        violations=list(verification.violations) if verification else [],
        knowledge_condition=outcome.knowledge_condition,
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
        evidence_ids=(
            list(verification.evidence_ids)
            if verification is not None
            else (
                list(outcome.mediation_result.evidence_ids)
                if outcome.mediation_result is not None
                else []
            )
        ),
        validation_source=None,
    )
    return store.save_review(review, actor=actor)


def classify_review_issue(review: ReviewDecision) -> str:
    """Map a review item to a queue filter."""

    if review.status == "deferred":
        return "deferred"
    if review.status != "pending":
        return review.status
    text = " | ".join(review.violations + review.review_reasons).lower()
    if "conflicting_rules" in text or "rule conflict" in text:
        return "rule_conflict"
    if "constraint_failed" in text:
        return "constraint_violation"
    if "not supported" in text or "demonstrated" in text:
        return "unsupported"
    if (
        "out_of_context" in text
        or "out-of-context" in text
        or "context mismatch" in text
    ):
        return "context_mismatch"
    return "pending"


def submit_feedback(store: ResearchStore, request: FeedbackRequest) -> FeedbackResponse:
    """Persist a reviewer decision and, when appropriate, a validated CL case.

    Rejections and deferrals never create positive correction examples.  An
    explicitly labelled ``oracle_simulation`` decision is stored with that
    label and is never presented as human feedback.
    """

    review = store.find_pending_review(request.run_id, request.cell_id)
    if review is None:
        review = ReviewDecision(
            decision_id=uuid.uuid4().hex,
            run_id=request.run_id,
            cell_id=request.cell_id,
            column=request.column,
            dataset=request.dataset,
            dirty_value=request.dirty_value,
            proposed_value=request.proposed_value,
            status="pending",
        )
    review.column = request.column
    review.dataset = request.dataset or review.dataset
    review.dirty_value = request.dirty_value
    review.proposed_value = request.proposed_value
    review.review_reasons = list(request.review_reasons or review.review_reasons)
    review.violations = list(request.violations or review.violations)
    review.knowledge_condition = (
        request.knowledge_condition or review.knowledge_condition
    )
    review.evidence_ids = list(request.evidence_ids or review.evidence_ids)
    review.row_context = dict(request.row_context or review.row_context)
    review.instruction = request.instruction or review.instruction
    review.validation_source = request.validation_source
    review.reviewer = request.reviewer
    review.note = request.note

    status_map = {
        "accept": "accepted",
        "edit": "edited",
        "reject": "rejected",
        "defer": "deferred",
        "confirm": "confirmed",
    }
    review.status = status_map[request.decision]  # type: ignore[assignment]

    case: Optional[Case] = None
    confirmed_value: Optional[ConfirmedValue] = None
    counterexample_rule_ids: List[str] = []
    if request.decision == "confirm":
        # Confirming the original value is not a correction and must not enter
        # the CL. It is stored separately for preservation checks.
        confirmed_value = ConfirmedValue(
            confirmation_id=f"confirmed-{uuid.uuid4().hex}",
            column=request.column,
            value=request.dirty_value,
            row_context=dict(request.row_context or review.row_context or {}),
            dataset_scope=request.dataset,
            run_id=request.run_id,
            cell_id=request.cell_id,
            reviewer=request.reviewer,
        )
        store.save_confirmed_value(
            confirmed_value,
            actor=request.reviewer or "reviewer",
            action="confirm_original",
        )
        review.final_value = request.dirty_value
    elif request.decision in {"accept", "edit"}:
        final_value = (
            request.proposed_value
            if request.decision == "accept"
            else request.final_value
        )
        if final_value is None:
            raise PromotionError(
                "accept/edit feedback requires a final corrected value"
            )
        review.final_value = final_value
        case = Case(
            case_id=f"case-{uuid.uuid4().hex}",
            column=request.column,
            dirty_value=request.dirty_value,
            corrected_value=final_value,
            row_context=dict(request.row_context or {}),
            dataset_scope=request.dataset,
            validation_source=request.validation_source,
            reviewer_decision=(
                "accepted" if request.decision == "accept" else "edited"
            ),
            evidence_ids=list(request.evidence_ids),
            metadata={
                "run_id": request.run_id,
                "cell_id": request.cell_id,
                "reviewer": request.reviewer,
                "note": request.note or "",
                "decision_id": review.decision_id,
                "instruction": request.instruction or "",
            },
        )
        store.save_case(case, actor=request.reviewer or "reviewer", action="feedback")
        # New validated corrections may contradict active promoted rules.
        for rule in store.list_rules(
            dataset=request.dataset, column=request.column, status="active"
        ):
            added, disabled = register_counterexample(
                store, rule, case, actor=request.reviewer or "system"
            )
            if added:
                counterexample_rule_ids.append(rule.rule_id)
            if disabled:
                store.audit(
                    "rule",
                    rule.rule_id,
                    "auto_disabled_from_feedback",
                    actor=request.reviewer or "system",
                    payload={"case_id": case.case_id},
                )
    else:
        review.final_value = None

    store.save_review(review, actor=request.reviewer or "reviewer")
    return FeedbackResponse(
        review=review,
        case=case,
        confirmed_value=confirmed_value,
        counterexample_rule_ids=counterexample_rule_ids,
    )


__all__ = [
    "PromotionError",
    "approve_candidate",
    "case_group_key",
    "classify_review_issue",
    "discover_candidates",
    "edit_candidate_scope",
    "enqueue_pending_review",
    "register_counterexample",
    "reject_candidate",
    "set_rule_status",
    "split_cases",
    "submit_feedback",
    "transformation_signature",
    "validate_candidate",
]
