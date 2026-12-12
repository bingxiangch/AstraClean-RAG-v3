"""Independent verification of a proposed repair.

Rule support and case support are computed independently: a candidate that
matches the deterministic rule candidate is *rule-supported*, even if no case
supports it, and vice versa.  Evidence conflict, out-of-context evidence and
unverified numeric changes are surfaced explicitly rather than being treated as
a pass.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence, Tuple

from .models import (
    Cell,
    CheckResult,
    ConstraintCheck,
    RetrievedKnowledge,
    Rule,
    RuleExecution,
    VerificationProfile,
)
from .rule_engine import (
    apply_transformation,
    check_output_constraints,
    parse_quantity,
    rule_applies_to_cell,
)

_QUANTITY_LIKE_RE = re.compile(
    r"^[+-]?(?:\d+(?:[.,]\d*)?|\.\d+)\s*(?:%|[A-Za-z]{1,8}\.?)?$"
)


def _close(left: float, right: float, tolerance: float = 1e-9) -> bool:
    return abs(left - right) <= tolerance * max(1.0, abs(left), abs(right))


def _quantity_like(value: Optional[str]) -> bool:
    """Whether a value is a bare number with an optional unit, not free text."""

    if value is None:
        return False
    return _QUANTITY_LIKE_RE.fullmatch(str(value).strip()) is not None


def generic_semantic_check(
    observed: Optional[str], candidate: Optional[str]
) -> CheckResult:
    """Check meaning preservation when no declared transformation is available.

    Percent-to-fraction, fraction-to-percent and same-unit formatting are
    independently checkable.  Everything else is ``unknown``.
    """

    observed_quantity = parse_quantity(observed)
    candidate_quantity = parse_quantity(candidate)
    if observed_quantity is None or candidate_quantity is None:
        return CheckResult(
            status="unknown",
            detail="observed or candidate is not a single parseable number",
        )

    if observed_quantity.unit == "%" and candidate_quantity.unit == "":
        expected = observed_quantity.value / 100.0
        passed = _close(candidate_quantity.value, expected)
        return CheckResult(
            status="pass" if passed else "fail",
            detail=f"expected {expected} for the percent-to-fraction convention"
            if not passed
            else "percent-to-fraction conversion is quantity preserving",
        )

    if observed_quantity.unit == "" and candidate_quantity.unit == "%":
        expected = observed_quantity.value * 100.0
        passed = _close(candidate_quantity.value, expected)
        return CheckResult(
            status="pass" if passed else "fail",
            detail=f"expected {expected} for a fraction-to-percent convention"
            if not passed
            else "fraction-to-percent conversion is quantity preserving",
        )

    if observed_quantity.unit == candidate_quantity.unit:
        passed = _close(observed_quantity.value, candidate_quantity.value)
        return CheckResult(
            status="pass" if passed else "fail",
            detail="same numeric quantity after formatting"
            if passed
            else "numeric value changed without a declared unit conversion",
        )

    return CheckResult(
        status="unknown",
        detail=(
            "units differ or are not comparable "
            f"({observed_quantity.unit or 'none'!r} vs "
            f"{candidate_quantity.unit or 'none'!r})"
        ),
    )


class RepairVerifier:
    """Compute a structured verification profile for a candidate repair."""

    def verify(
        self,
        cell: Cell,
        candidate: Optional[str],
        knowledge: RetrievedKnowledge,
        *,
        evidence_ids: Optional[Sequence[str]] = None,
        rule_execution: Optional[RuleExecution] = None,
        case_candidate: Any = None,
    ) -> VerificationProfile:
        evidence_ids = list(evidence_ids or [])
        if candidate is None:
            return VerificationProfile(
                candidate=None,
                evidence_ids=evidence_ids,
                violations=["no_candidate"],
                requires_review=True,
                review_reasons=["no repair candidate was produced"],
                details={"observed_value": cell.value},
            )

        applicable_rules: List[Rule] = [
            retrieved.rule
            for retrieved in knowledge.rules
            if rule_applies_to_cell(retrieved.rule, cell)
        ]
        in_context_cases = [
            retrieved.case
            for retrieved in knowledge.cases
            if retrieved.context_status == "in_context"
        ]
        in_context_case_ids = [case.case_id for case in in_context_cases]
        violations: List[str] = []
        review_reasons: List[str] = []
        constraint_checks: List[ConstraintCheck] = []

        for rule in applicable_rules:
            if rule.output_constraints is None:
                continue
            rule_checks = check_output_constraints(rule, candidate)
            constraint_checks.extend(rule_checks)
            for check in rule_checks:
                if check.status == "fail":
                    violations.append(
                        f"constraint_failed:{rule.rule_id}:{check.constraint}"
                    )
                    review_reasons.append(
                        f"candidate violates {check.constraint} from rule {rule.rule_id}"
                    )

        # --- Rule support -------------------------------------------------
        rule_candidate = (
            rule_execution.value
            if rule_execution is not None and rule_execution.status == "applied"
            else None
        )
        support_rule_ids: List[str] = []
        rule_support = "absent"
        if rule_candidate is not None and rule_candidate == candidate:
            rule_support = "demonstrated"
            support_rule_ids = list(
                rule_execution.applied_rule_ids if rule_execution is not None else []
            )

        # --- Case support -------------------------------------------------
        support_case_ids: List[str] = []
        case_support = "absent"
        if case_candidate is not None:
            source_ids = list(getattr(case_candidate, "source_ids", []) or [])
            if (
                getattr(case_candidate, "value", None) == candidate
                and source_ids
                and all(case_id in in_context_case_ids for case_id in source_ids)
            ):
                case_support = "demonstrated"
                support_case_ids = source_ids

        if case_support == "absent":
            plausible_ids = [
                case.case_id
                for case in in_context_cases
                if case.corrected_value == candidate
            ]
            if plausible_ids:
                case_support = "plausible"
                support_case_ids = plausible_ids

        # --- Evidence conflict -------------------------------------------
        evidence_conflict = (
            rule_candidate is not None
            and case_candidate is not None
            and getattr(case_candidate, "value", None) != rule_candidate
        )
        if evidence_conflict:
            violations.append("conflicting_rule_case_candidates")
            review_reasons.append(
                "the deterministic rule candidate and the adapted case candidate disagree"
            )

        if rule_support != "demonstrated" and case_support != "demonstrated":
            review_reasons.append(
                "candidate is not supported by an applicable rule or an "
                "in-context case adaptation"
            )

        # --- Semantic preservation and risk ------------------------------
        semantic, semantic_basis = self._semantic_preservation(
            cell, candidate, applicable_rules, case_candidate
        )
        if semantic.status == "fail":
            violations.append("semantic_preservation_failed")
            review_reasons.append(f"semantic preservation failed: {semantic.detail}")

        if semantic.status == "pass":
            semantic_risk = "none"
        elif semantic.status == "fail":
            semantic_risk = "conflict"
        elif evidence_conflict:
            semantic_risk = "conflict"
        elif _quantity_like(cell.value) or _quantity_like(candidate):
            semantic_risk = "numeric_unverified"
            review_reasons.append(
                "semantic preservation is unknown for a numeric/unit value and "
                "no declared transformation basis is available"
            )
        else:
            semantic_risk = "unknown_text"

        scope_check = self._evidence_scope(
            knowledge,
            evidence_ids,
            rule_execution,
            violations,
            review_reasons,
        )

        supported = rule_support == "demonstrated" or case_support == "demonstrated"
        requires_review = (
            bool(violations)
            or not supported
            or semantic_risk in {"numeric_unverified", "conflict"}
            or scope_check == "fail"
        )

        deduped_reasons: List[str] = []
        for reason in review_reasons:
            if reason not in deduped_reasons:
                deduped_reasons.append(reason)

        return VerificationProfile(
            candidate=candidate,
            constraint_checks=constraint_checks,
            rule_support=rule_support,  # type: ignore[arg-type]
            case_support=case_support,  # type: ignore[arg-type]
            semantic_preservation=semantic.status,
            semantic_risk=semantic_risk,  # type: ignore[arg-type]
            scope_check=scope_check,
            evidence_ids=evidence_ids,
            violations=violations,
            requires_review=requires_review,
            review_reasons=deduped_reasons,
            support_rule_ids=support_rule_ids,
            support_case_ids=support_case_ids,
            applicable_rule_ids=[rule.rule_id for rule in applicable_rules],
            in_context_case_ids=in_context_case_ids,
            details={
                "observed_value": cell.value,
                "semantic_detail": semantic.detail,
                "semantic_basis": semantic_basis,
                "evidence_conflict": evidence_conflict,
                "quantity_like": _quantity_like(cell.value) or _quantity_like(candidate),
                "constraint_failure_count": sum(
                    1 for check in constraint_checks if check.status == "fail"
                ),
                "unknown_constraint_count": sum(
                    1 for check in constraint_checks if check.status == "unknown"
                ),
            },
        )

    @staticmethod
    def _semantic_preservation(
        cell: Cell,
        candidate: str,
        applicable_rules: List[Rule],
        case_candidate: Any,
    ) -> Tuple[CheckResult, List[str]]:
        expected: List[str] = []
        basis: List[str] = []
        for rule in applicable_rules:
            transformation = rule.transformation
            if transformation is None or transformation.kind != "numeric_transformation":
                continue
            result = apply_transformation(transformation, cell.value, cell.context)
            if result.status == "applied" and result.value is not None:
                expected.append(result.value)
                basis.append(f"rule:{rule.rule_id}")

        if (
            case_candidate is not None
            and getattr(case_candidate, "transformation", None) is not None
            and case_candidate.transformation.kind == "numeric_transformation"
        ):
            expected.append(str(case_candidate.value))
            basis.extend(
                f"case:{case_id}"
                for case_id in (getattr(case_candidate, "source_ids", []) or [])
            )

        if expected:
            if len(set(expected)) > 1:
                return (
                    CheckResult(
                        status="fail",
                        detail="declared transformations produce conflicting expected values",
                    ),
                    basis,
                )
            if candidate in expected:
                return (
                    CheckResult(
                        status="pass",
                        detail="candidate matches a declared transformation",
                    ),
                    basis,
                )
            return (
                CheckResult(
                    status="fail",
                    detail=(
                        "candidate does not match the declared transformation "
                        f"(expected {expected[0]})"
                    ),
                ),
                basis,
            )
        return generic_semantic_check(cell.value, candidate), []

    @staticmethod
    def _evidence_scope(
        knowledge: RetrievedKnowledge,
        evidence_ids: List[str],
        rule_execution: Optional[RuleExecution],
        violations: List[str],
        review_reasons: List[str],
    ) -> str:
        retrieved_rule_ids = {retrieved.rule.rule_id for retrieved in knowledge.rules}
        retrieved_case_ids = {retrieved.case.case_id for retrieved in knowledge.cases}
        out_of_context_ids = set(knowledge.trace.out_of_context_case_ids)
        scope_failed = False

        if rule_execution is not None and rule_execution.conflicts:
            scope_failed = True
            violations.append("conflicting_rules")
            review_reasons.append(
                "multiple applicable executable rules disagree; no candidate "
                "is trusted without review"
            )

        def parts(evidence_id: str) -> Tuple[str, str]:
            if evidence_id.startswith("rule:"):
                return "rule", evidence_id[len("rule:") :]
            if evidence_id.startswith("case:"):
                return "case", evidence_id[len("case:") :]
            return "any", evidence_id

        unknown_ids: List[str] = []
        for evidence_id in evidence_ids:
            kind, bare = parts(evidence_id)
            if kind == "rule" and bare in retrieved_rule_ids:
                continue
            if kind == "case" and bare in retrieved_case_ids:
                continue
            if kind == "any" and (
                bare in retrieved_rule_ids or bare in retrieved_case_ids
            ):
                continue
            unknown_ids.append(evidence_id)
        if unknown_ids:
            scope_failed = True
            for evidence_id in unknown_ids:
                violations.append(f"unknown_evidence_id:{evidence_id}")
            review_reasons.append(
                "the proposal cites evidence that was not retrieved: "
                + ", ".join(unknown_ids)
            )

        cited_out_of_context = []
        for evidence_id in evidence_ids:
            kind, bare = parts(evidence_id)
            if kind in {"case", "any"} and bare in out_of_context_ids:
                cited_out_of_context.append(evidence_id)
        if cited_out_of_context:
            scope_failed = True
            for evidence_id in cited_out_of_context:
                violations.append(f"out_of_context_evidence:{evidence_id}")
            review_reasons.append(
                "the proposal cites out-of-context cases: "
                + ", ".join(cited_out_of_context)
            )

        if scope_failed:
            return "fail"
        if evidence_ids:
            return "pass"
        return "unknown"


def verify_candidate(
    cell: Cell,
    candidate: str,
    knowledge: RetrievedKnowledge,
    **kwargs: Any,
) -> VerificationProfile:
    """Convenience wrapper used by the API and tests."""

    return RepairVerifier().verify(cell, candidate, knowledge, **kwargs)


__all__ = [
    "RepairVerifier",
    "generic_semantic_check",
    "verify_candidate",
]
