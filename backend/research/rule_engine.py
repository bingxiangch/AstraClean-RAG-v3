"""Safe, deterministic rule execution for the research engine.

Only the operations listed in the journal-extension transform language are
implemented.  There is no ``eval``, no dynamic import and no execution of
user-provided code.  Unknown transformation kinds are reported as ``failed``.

The engine distinguishes:

* applicability (column, dataset, policy, context scope, preconditions),
* execution (``applied`` / ``not_applicable`` / ``ambiguous`` / ``conflict`` /
  ``failed``), and
* constraint checking (a candidate satisfying a constraint is not thereby
  proven correct).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import (
    Candidate,
    Case,
    Cell,
    CheckResult,
    CheckStatus,
    ConstraintCheck,
    KnowledgeCondition,
    OutputConstraints,
    RetrievedCase,
    Rule,
    RuleApplyStatus,
    RuleExecution,
    RuleResult,
    TransformSpec,
)

KIND_ORDER: Tuple[str, ...] = (
    "exact_value_mapping",
    "numeric_transformation",
    "token_mapping",
    "domain_constraint",
    "character_normalization",
    "case_normalization",
)
_KIND_RANK = {kind: rank for rank, kind in enumerate(KIND_ORDER)}

_NUMBER_RE = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?![\w.])")
_TRAILING_UNIT_RE = re.compile(r"([A-Za-z]+)\s*$")


# ---------------------------------------------------------------------------
# Normalisation and scope matching
# ---------------------------------------------------------------------------


def normalise_column(value: Any) -> str:
    """Normalise a column name for robust matching across legacy files.

    ``PhoneNumber``, ``phone_number`` and ``phonenumber`` match; the original
    value is never rewritten in stored knowledge.
    """

    if value is None:
        return ""
    return re.sub(r"[\s_\-]+", "", str(value)).casefold()


def normalise_context_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().casefold()


def normalise_dataset(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().casefold()
    # The benchmark directory is ``beers`` while the bundled knowledge rows
    # use ``beer``. Treat them as one dataset everywhere.
    if text in {"beer", "beers"}:
        return "beers"
    return text


def context_matches(scope: Dict[str, Any], context: Dict[str, Any]) -> bool:
    """True only when every scoped key is present and equal.

    Missing context is not treated as a match: scoped knowledge is applicable
    only when its scope can actually be checked.
    """

    if not scope:
        return True
    context = context or {}
    for key, expected in scope.items():
        if key not in context:
            return False
        if normalise_context_value(context[key]) != normalise_context_value(expected):
            return False
    return True


def context_relation(
    scope: Dict[str, Any], context: Dict[str, Any]
) -> str:
    """Classify a case context as in-context, out-of-context or unknown."""

    if not scope:
        return "in_context"
    context = context or {}
    unknown = False
    for key, expected in scope.items():
        if key not in context:
            unknown = True
            continue
        if normalise_context_value(context[key]) != normalise_context_value(expected):
            return "out_of_context"
    return "unknown" if unknown else "in_context"


def _scope_matches(
    *,
    rule_dataset: Optional[str],
    cell_dataset: Optional[str],
    rule_policy: Optional[str],
    cell_policy: Optional[str],
) -> bool:
    if rule_dataset and normalise_dataset(rule_dataset) != normalise_dataset(cell_dataset):
        return False
    if rule_policy and normalise_context_value(rule_policy) != normalise_context_value(cell_policy):
        return False
    return True


# ---------------------------------------------------------------------------
# Preconditions
# ---------------------------------------------------------------------------


def preconditions_hold(
    preconditions: Dict[str, Any], value: Optional[str], context: Dict[str, Any]
) -> bool:
    """Evaluate the small, declarative precondition language.

    Unknown keys make the rule inapplicable rather than being silently ignored.
    """

    if not preconditions:
        return True
    text = "" if value is None else str(value)
    for key, expected in preconditions.items():
        if key == "regex":
            pattern = str(expected)
            if len(pattern) > 500:
                return False
            try:
                if re.search(pattern, text) is None:
                    return False
            except re.error:
                return False
        elif key == "value_in":
            if text not in {str(item) for item in expected}:
                return False
        elif key == "value_not_in":
            if text in {str(item) for item in expected}:
                return False
        elif key == "contains":
            if str(expected) not in text:
                return False
        elif key == "startswith":
            if not text.startswith(str(expected)):
                return False
        elif key == "endswith":
            if not text.endswith(str(expected)):
                return False
        elif key == "min_length":
            if len(text) < int(expected):
                return False
        elif key == "max_length":
            if len(text) > int(expected):
                return False
        elif key == "value_type":
            if str(expected) == "number":
                number, reason = parse_single_number(text)
                if number is None:
                    return False
            elif str(expected) == "text":
                if not text:
                    return False
            else:
                return False
        elif key == "context":
            if not isinstance(expected, dict):
                return False
            if not context_matches(expected, context):
                return False
        else:
            # No dynamic dispatch: unknown precondition means "not applicable".
            return False
    return True


def rule_applies(
    rule: Rule,
    *,
    column: Optional[str] = None,
    dataset: Optional[str] = None,
    policy_version: Optional[str] = None,
    value: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
    require_active: bool = True,
) -> bool:
    """Check status, column, dataset/policy scope, context scope and preconditions.

    ``require_active=False`` is used only when validating a candidate rule that
    is not active yet; runtime repair always requires an active rule.
    """

    if require_active and rule.status != "active":
        return False
    if column is not None and normalise_column(rule.column) != normalise_column(column):
        return False
    if not _scope_matches(
        rule_dataset=rule.dataset_scope,
        cell_dataset=dataset,
        rule_policy=rule.policy_version,
        cell_policy=policy_version,
    ):
        return False
    context = context or {}
    if not context_matches(rule.context_scope, context):
        return False
    if not preconditions_hold(rule.preconditions, value, context):
        return False
    return True


def rule_applies_to_cell(rule: Rule, cell: Cell) -> bool:
    return rule_applies(
        rule,
        column=cell.column,
        dataset=cell.dataset,
        policy_version=cell.policy_version,
        value=cell.value,
        context=cell.context,
    )


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str


def parse_single_number(text: Optional[str]) -> Tuple[Optional[float], str]:
    """Parse exactly one number from ``text``.

    Returns ``(value, "")`` on success and ``(None, reason)`` otherwise.  The
    reason values are stable and suitable for traces.
    """

    if text is None:
        return None, "empty"
    working = str(text).replace(",", "")
    matches = _NUMBER_RE.findall(working)
    if not matches:
        return None, "no_number"
    if len(matches) > 1:
        return None, "multiple_numbers"
    try:
        number = float(matches[0])
    except ValueError:
        return None, "parse_error"
    if not math.isfinite(number):
        return None, "non_finite"
    return number, ""


def parse_quantity(text: Optional[str]) -> Optional[Quantity]:
    """Parse a number plus a simple trailing unit or percent sign."""

    number, reason = parse_single_number(text)
    if number is None:
        return None
    raw = "" if text is None else str(text).strip()
    if "%" in raw:
        return Quantity(number, "%")
    match = _TRAILING_UNIT_RE.search(raw)
    if match:
        return Quantity(number, match.group(1).lower())
    return Quantity(number, "")


def _decimals(text: Optional[str]) -> Optional[int]:
    if text is None:
        return None
    match = re.search(r"\.(\d+)", str(text))
    if match:
        return len(match.group(1))
    return None


def _format_number(value: float) -> str:
    if value == 0:
        return "0"
    if float(value).is_integer():
        return str(int(value))
    rendered = f"{value:.12f}".rstrip("0").rstrip(".")
    return rendered or "0"


# ---------------------------------------------------------------------------
# Transform execution
# ---------------------------------------------------------------------------


def _rule_result(
    rule_id: str,
    spec: Optional[TransformSpec],
    status: RuleApplyStatus,
    value: Optional[str] = None,
    **details: Any,
) -> RuleResult:
    return RuleResult(
        rule_id=rule_id,
        status=status,
        value=value,
        transformation=spec,
        details=details,
    )


def _unchanged_or_applied(
    rule_id: str, spec: TransformSpec, before: str, after: str, **details: Any
) -> RuleResult:
    if after == before:
        return _rule_result(
            rule_id, spec, "not_applicable", None, reason="unchanged", **details
        )
    return _rule_result(rule_id, spec, "applied", after, **details)


def apply_transformation(
    spec: Optional[TransformSpec],
    value: Optional[str],
    context: Optional[Dict[str, Any]] = None,
    *,
    rule_id: str = "",
) -> RuleResult:
    """Apply one restricted transformation.

    No exception from a malformed rule escapes as a crash: the result is
    ``failed`` with an error detail so the orchestrator can route to review.
    """

    if spec is None:
        return _rule_result(rule_id, None, "failed", None, error="no_transformation")

    before = "" if value is None else str(value)
    params = spec.params or {}
    kind = spec.kind

    try:
        if kind == "case_normalization":
            mode = str(params.get("mode", "lower")).lower()
            if mode == "lower":
                after = before.lower()
            elif mode == "upper":
                after = before.upper()
            elif mode == "title":
                after = before.title()
            else:
                return _rule_result(
                    rule_id, spec, "failed", None, error=f"unknown_case_mode:{mode}"
                )
            return _unchanged_or_applied(rule_id, spec, before, after, mode=mode)

        if kind == "character_normalization":
            remove = params.get("remove", [])
            if isinstance(remove, str):
                remove_chars = set(remove)
            else:
                remove_chars = {str(ch) for ch in (remove or [])}
            normalize_ws = bool(params.get("normalize_whitespace", False))
            strip = bool(params.get("strip", True))
            if not remove_chars and not normalize_ws:
                return _rule_result(
                    rule_id, spec, "failed", None, error="empty_character_spec"
                )
            after = before
            if remove_chars:
                after = "".join(ch for ch in after if ch not in remove_chars)
            if normalize_ws:
                after = re.sub(r"\s+", " ", after)
            if strip:
                after = after.strip()
            return _unchanged_or_applied(
                rule_id,
                spec,
                before,
                after,
                removed=sorted(remove_chars),
                normalized_whitespace=normalize_ws,
            )

        if kind == "numeric_transformation":
            input_unit = params.get("input_unit")
            working = before
            if input_unit is not None:
                unit_text = str(input_unit)
                if unit_text not in working:
                    return _rule_result(
                        rule_id,
                        spec,
                        "not_applicable",
                        None,
                        reason="input_unit_missing",
                    )
                working = working.replace(unit_text, "")
            number, reason = parse_single_number(working)
            if number is None:
                status: RuleApplyStatus = (
                    "ambiguous" if reason == "multiple_numbers" else "not_applicable"
                )
                return _rule_result(
                    rule_id, spec, status, None, reason=reason
                )
            scale = float(params.get("scale", 1.0))
            offset = float(params.get("offset", 0.0))
            converted = number * scale + offset
            if not math.isfinite(converted):
                return _rule_result(
                    rule_id, spec, "failed", None, error="non_finite_result"
                )
            decimals = params.get("decimals")
            if decimals is not None:
                after = f"{converted:.{int(decimals)}f}"
            else:
                after = _format_number(converted)
                zero_pad = params.get("zero_pad")
                if zero_pad is not None:
                    after = after.zfill(int(zero_pad))
            output_unit = params.get("output_unit")
            if output_unit is not None:
                after = f"{after}{output_unit}"
            return _unchanged_or_applied(
                rule_id,
                spec,
                before,
                after,
                parsed=number,
                scale=scale,
                offset=offset,
            )

        if kind == "token_mapping":
            mapping = params.get("mapping") or {}
            if not isinstance(mapping, dict) or not mapping:
                return _rule_result(
                    rule_id, spec, "failed", None, error="empty_token_mapping"
                )
            mapping = {str(key): str(val) for key, val in mapping.items()}
            case_sensitive = bool(params.get("case_sensitive", False))
            flags = 0 if case_sensitive else re.IGNORECASE
            keys = sorted(mapping, key=len, reverse=True)
            pattern = re.compile(
                r"(?<![A-Za-z0-9_])(?:"
                + "|".join(re.escape(key) for key in keys)
                + r")(?![A-Za-z0-9_])",
                flags,
            )
            lookup = (
                mapping
                if case_sensitive
                else {key.casefold(): value for key, value in mapping.items()}
            )
            replacements = {"count": 0}

            def _replace(match: re.Match[str]) -> str:
                key = match.group(0)
                replacement = (
                    lookup.get(key)
                    if case_sensitive
                    else lookup.get(key.casefold())
                )
                if replacement is None:
                    return key
                replacements["count"] += 1
                return replacement

            after = pattern.sub(_replace, before)
            return _unchanged_or_applied(
                rule_id,
                spec,
                before,
                after,
                replacements=replacements["count"],
                case_sensitive=case_sensitive,
            )

        if kind == "exact_value_mapping":
            mapping = params.get("mapping") or {}
            if not isinstance(mapping, dict) or not mapping:
                return _rule_result(
                    rule_id, spec, "failed", None, error="empty_exact_mapping"
                )
            case_sensitive = bool(params.get("case_sensitive", True))
            mapping = {str(key): str(val) for key, val in mapping.items()}
            if case_sensitive:
                after = mapping.get(before)
            else:
                folded = {key.casefold(): value for key, value in mapping.items()}
                after = folded.get(before.casefold())
            if after is None:
                return _rule_result(
                    rule_id, spec, "not_applicable", None, reason="value_not_mapped"
                )
            return _unchanged_or_applied(rule_id, spec, before, after)

        if kind == "domain_constraint":
            allowed = [str(item) for item in (params.get("allowed_values") or [])]
            if not allowed:
                return _rule_result(
                    rule_id, spec, "failed", None, error="empty_allowed_values"
                )
            case_sensitive = bool(params.get("case_sensitive", False))
            snap_unique = bool(params.get("snap_unique", True))
            max_distance = int(params.get("max_edit_distance", 2))
            if case_sensitive:
                if before in allowed:
                    return _rule_result(
                        rule_id, spec, "not_applicable", None, reason="already_valid"
                    )
                candidates = [item for item in allowed if item != before]
                folded_before = before
                distance = lambda left, right: _levenshtein(left, right)
            else:
                folded_before = before.casefold()
                if any(item.casefold() == folded_before for item in allowed):
                    return _rule_result(
                        rule_id, spec, "not_applicable", None, reason="already_valid"
                    )
                candidates = [
                    item for item in allowed if item.casefold() != folded_before
                ]
                distance = lambda left, right: _levenshtein(
                    left.casefold(), right.casefold()
                )
            if not snap_unique:
                return _rule_result(
                    rule_id, spec, "not_applicable", None, reason="no_snap_configured"
                )
            near = [
                item
                for item in candidates
                if distance(folded_before, item) <= max_distance
            ]
            if len(near) == 1:
                return _unchanged_or_applied(
                    rule_id,
                    spec,
                    before,
                    near[0],
                    edit_distance=distance(folded_before, near[0]),
                )
            if len(near) > 1:
                return _rule_result(
                    rule_id,
                    spec,
                    "ambiguous",
                    None,
                    reason="multiple_domain_candidates",
                    candidates=near,
                )
            return _rule_result(
                rule_id, spec, "not_applicable", None, reason="no_domain_candidate"
            )

        return _rule_result(
            rule_id, spec, "failed", None, error=f"unsupported_kind:{kind}"
        )
    except Exception as exc:  # malformed rule parameters
        return _rule_result(
            rule_id, spec, "failed", None, error=f"{type(exc).__name__}: {exc}"
        )


def _levenshtein(left: str, right: str) -> int:
    """Small, dependency-free edit distance used only for domain snapping."""

    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (left_char != right_char)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def levenshtein(left: str, right: str) -> int:
    """Public edit-distance helper for experiment error taxonomy."""

    return _levenshtein(left, right)


# ---------------------------------------------------------------------------
# Constraint checking
# ---------------------------------------------------------------------------


def check_output_constraints(
    rule: Rule, candidate: Optional[str]
) -> List[ConstraintCheck]:
    """Return one check per declared constraint.

    No constraints means no checks (the verifier reports ``unknown``, never
    ``pass``).
    """

    constraints: Optional[OutputConstraints] = rule.output_constraints
    if constraints is None:
        return []
    checks: List[ConstraintCheck] = []
    text = None if candidate is None else str(candidate)

    if constraints.allowed_values is not None:
        allowed = {str(item) for item in constraints.allowed_values}
        status: CheckStatus = "pass" if text in allowed else "fail"
        checks.append(
            ConstraintCheck(
                rule_id=rule.rule_id,
                constraint="allowed_values",
                status=status,
                detail="" if status == "pass" else "candidate is not an allowed value",
            )
        )

    if constraints.regex is not None:
        pattern = str(constraints.regex)
        if len(pattern) > 500:
            checks.append(
                ConstraintCheck(
                    rule_id=rule.rule_id,
                    constraint="regex",
                    status="unknown",
                    detail="pattern too long to evaluate",
                )
            )
        else:
            try:
                passed = text is not None and re.fullmatch(pattern, text) is not None
                checks.append(
                    ConstraintCheck(
                        rule_id=rule.rule_id,
                        constraint="regex",
                        status="pass" if passed else "fail",
                        detail="" if passed else "candidate does not match the pattern",
                    )
                )
            except re.error as exc:
                checks.append(
                    ConstraintCheck(
                        rule_id=rule.rule_id,
                        constraint="regex",
                        status="unknown",
                        detail=f"invalid pattern: {exc}",
                    )
                )

    if constraints.value_type == "number":
        number, reason = parse_single_number(text)
        passed = number is not None
        checks.append(
            ConstraintCheck(
                rule_id=rule.rule_id,
                constraint="value_type:number",
                status="pass" if passed else "fail",
                detail="" if passed else f"not a single number: {reason}",
            )
        )

    if constraints.min_value is not None or constraints.max_value is not None:
        number, reason = parse_single_number(text)
        if number is None:
            checks.append(
                ConstraintCheck(
                    rule_id=rule.rule_id,
                    constraint="numeric_range",
                    status="fail",
                    detail=f"not a single number: {reason}",
                )
            )
        else:
            ok = True
            if constraints.min_value is not None and number < float(constraints.min_value):
                ok = False
            if constraints.max_value is not None and number > float(constraints.max_value):
                ok = False
            checks.append(
                ConstraintCheck(
                    rule_id=rule.rule_id,
                    constraint="numeric_range",
                    status="pass" if ok else "fail",
                    detail=""
                    if ok
                    else "candidate is outside the declared numeric range",
                )
            )
    return checks


def check_constraint(
    rule: Rule, candidate: Optional[str], context: Optional[Dict[str, Any]] = None
) -> CheckResult:
    """Combined constraint result for one rule.

    ``unknown`` is preserved when no machine-checkable constraint exists or
    when a constraint cannot be evaluated.
    """

    checks = check_output_constraints(rule, candidate)
    if not checks:
        return CheckResult(status="unknown", detail="no machine-checkable constraints")
    if any(check.status == "fail" for check in checks):
        failures = [f"{check.constraint}: {check.detail}" for check in checks if check.status == "fail"]
        return CheckResult(status="fail", detail="; ".join(failures))
    if all(check.status == "pass" for check in checks):
        return CheckResult(status="pass", detail="all constraints passed")
    return CheckResult(status="unknown", detail="at least one constraint could not be evaluated")


# ---------------------------------------------------------------------------
# Rule chains and conflicts
# ---------------------------------------------------------------------------


def execute_rules(
    rules: Sequence[Rule],
    value: Optional[str],
    context: Optional[Dict[str, Any]] = None,
    *,
    column: Optional[str] = None,
    dataset: Optional[str] = None,
    policy_version: Optional[str] = None,
) -> RuleExecution:
    """Execute applicable executable rules in canonical order.

    Two applicable rules of the same kind that produce different outputs are a
    conflict; the chain does not silently select one of them.  A conflict makes
    the whole candidate unavailable (``value=None``) because a partial chain is
    not a trustworthy repair proposal.
    """

    context = context or {}
    applicable = [
        rule
        for rule in rules
        if rule.transformation is not None
        and rule_applies(
            rule,
            column=column,
            dataset=dataset,
            policy_version=policy_version,
            value=value,
            context=context,
        )
    ]
    applicable.sort(key=lambda rule: _KIND_RANK.get(rule.transformation.kind, 99))

    current = "" if value is None else str(value)
    changed = False
    applied_rule_ids: List[str] = []
    results: List[RuleResult] = []
    conflicts: List[Dict[str, Any]] = []

    for kind in KIND_ORDER:
        group = [rule for rule in applicable if rule.transformation and rule.transformation.kind == kind]
        if not group:
            continue
        outputs: Dict[str, List[str]] = {}
        group_results: List[RuleResult] = []
        for rule in group:
            result = apply_transformation(
                rule.transformation, current, context, rule_id=rule.rule_id
            )
            group_results.append(result)
            if result.status == "applied" and result.value is not None:
                outputs.setdefault(result.value, []).append(rule.rule_id)
        results.extend(group_results)

        if len(outputs) > 1:
            conflicts.append(
                {
                    "kind": kind,
                    "outputs": {out: ids for out, ids in outputs.items()},
                    "message": "multiple applicable rules of the same kind disagree",
                }
            )
            return RuleExecution(
                status="conflict",
                value=None,
                applied_rule_ids=applied_rule_ids,
                conflicts=conflicts,
                results=results,
            )

        if len(outputs) == 1:
            output, rule_ids = next(iter(outputs.items()))
            current = output
            changed = True
            applied_rule_ids.extend(rule_ids)

    if not changed:
        if any(result.status == "failed" for result in results):
            status: RuleApplyStatus = "failed"
        elif any(result.status == "ambiguous" for result in results):
            status = "ambiguous"
        else:
            status = "not_applicable"
        return RuleExecution(
            status=status,
            value=None,
            applied_rule_ids=applied_rule_ids,
            conflicts=conflicts,
            results=results,
        )

    return RuleExecution(
        status="applied",
        value=current,
        applied_rule_ids=applied_rule_ids,
        conflicts=conflicts,
        results=results,
    )


def rule_is_certified(rule: Rule) -> bool:
    """Whether a rule may be used on the deterministic fast path.

    Certification must be traceable to an independent validation split, with a
    measured precision and a clean-value preservation check.  Certification
    flags without a source or without enough independent applications do not
    qualify.
    """

    certification = rule.certification or {}
    if certification.get("certified") is not True:
        return False
    if certification.get("clean_value_preservation") is not True:
        return False
    if certification.get("validation_source") not in {
        "development_split",
        "grouped_holdout",
        "scope_revalidation",
    }:
        return False

    applications = certification.get(
        "applications", certification.get("validation_applications")
    )
    try:
        if applications is None or int(applications) < 3:
            return False
    except (TypeError, ValueError):
        return False

    precision = certification.get("repair_precision")
    if precision is None:
        return False
    try:
        if float(precision) < 0.95:
            return False
    except (TypeError, ValueError):
        return False
    return True


# ---------------------------------------------------------------------------
# Transformation inference and case adaptation
# ---------------------------------------------------------------------------


def infer_transformations(
    dirty_value: Optional[str], corrected_value: Optional[str]
) -> List[TransformSpec]:
    """Infer safe transformations that map a dirty value to its correction.

    The list is ordered from general to specific.  Every candidate is validated
    by executing it on the source value; no unvalidated inference is returned.
    """

    if dirty_value is None or corrected_value is None:
        return []
    dirty = str(dirty_value)
    clean = str(corrected_value)
    if dirty == clean:
        return []

    inferred: List[TransformSpec] = []

    def params_key(params: Dict[str, Any]) -> str:
        # ``None`` and an absent optional parameter are the same operation.
        return json.dumps(
            {key: value for key, value in params.items() if value is not None},
            sort_keys=True,
            default=str,
        )

    def add(spec: TransformSpec) -> None:
        result = apply_transformation(spec, dirty)
        if result.status == "applied" and result.value == clean:
            key = (spec.kind, params_key(spec.params))
            if all(
                (existing.kind, params_key(existing.params)) != key
                for existing in inferred
            ):
                inferred.append(spec)

    # 1. Case normalisation.
    if dirty.casefold() == clean.casefold():
        if clean.isupper():
            mode = "upper"
        elif clean.islower():
            mode = "lower"
        else:
            mode = "title"
        add(TransformSpec(kind="case_normalization", params={"mode": mode}))

    # 2. Character normalisation (punctuation and whitespace only).
    removable = sorted(
        {
            char
            for char in set(dirty)
            if char not in clean and not char.isalnum() and not char.isspace()
        }
    )
    add(
        TransformSpec(
            kind="character_normalization",
            params={"remove": removable, "normalize_whitespace": True},
        )
    )

    # 3. Numeric transformations.
    dirty_quantity = parse_quantity(dirty)
    clean_quantity = parse_quantity(clean)
    if dirty_quantity is not None and clean_quantity is not None:
        decimals = _decimals(clean)
        zero_pad = None
        if (
            clean_quantity.unit == ""
            and dirty_quantity.value == clean_quantity.value
            and re.fullmatch(r"0+\d+", clean)
        ):
            zero_pad = len(clean)
        add(
            TransformSpec(
                kind="numeric_transformation",
                params={
                    "scale": 1.0,
                    "decimals": decimals,
                    "input_unit": None,
                    "output_unit": clean_quantity.unit,
                    "zero_pad": zero_pad,
                },
            )
        )
        if dirty_quantity.unit == "%" and clean_quantity.unit == "":
            add(
                TransformSpec(
                    kind="numeric_transformation",
                    params={
                        "scale": 0.01,
                        "decimals": decimals,
                        "input_unit": "%",
                        "output_unit": "",
                    },
                )
            )
        if dirty_quantity.unit == "" and clean_quantity.unit == "%":
            add(
                TransformSpec(
                    kind="numeric_transformation",
                    params={
                        "scale": 100.0,
                        "decimals": decimals,
                        "input_unit": None,
                        "output_unit": "%",
                    },
                )
            )
        if (
            dirty_quantity.unit
            and clean_quantity.unit == ""
            and abs(dirty_quantity.value - clean_quantity.value) < 1e-12
        ):
            add(
                TransformSpec(
                    kind="numeric_transformation",
                    params={
                        "scale": 1.0,
                        "decimals": decimals,
                        "input_unit": None,
                        "output_unit": "",
                    },
                )
            )

    # 4. Whole-token mapping.  A single-token replacement is indistinguishable
    # from an exact mapping and is therefore not promoted as a transferable
    # transformation.
    dirty_tokens = re.findall(r"\S+", dirty)
    clean_tokens = re.findall(r"\S+", clean)
    if len(dirty_tokens) >= 2 and len(dirty_tokens) == len(clean_tokens):
        mapping = {
            source: target
            for source, target in zip(dirty_tokens, clean_tokens)
            if source != target
        }
        if mapping:
            add(
                TransformSpec(
                    kind="token_mapping",
                    params={"mapping": mapping, "case_sensitive": True},
                )
            )

    # 5. Exact mapping is always the most specific fallback.
    add(
        TransformSpec(
            kind="exact_value_mapping",
            params={"mapping": {dirty: clean}, "case_sensitive": True},
        )
    )
    return inferred


def adapt_case(
    case: Case, value: Optional[str], context: Optional[Dict[str, Any]] = None
) -> Optional[Candidate]:
    """Apply the most general inferred transformation of a case to a new value.

    Exact dirty-to-clean maps are never promoted into transferable adaptations
    for a different dirty value; they are only used when the current value is
    exactly the case's dirty value.
    """

    context = context or {}
    current = "" if value is None else str(value)
    for spec in infer_transformations(case.dirty_value, case.corrected_value):
        if spec.kind == "exact_value_mapping":
            continue
        result = apply_transformation(spec, current, context)
        if result.status == "applied" and result.value is not None:
            return Candidate(
                source="case",
                value=result.value,
                source_ids=[case.case_id],
                transformation=spec,
            )

    if current == case.dirty_value and current != case.corrected_value:
        return Candidate(
            source="case",
            value=case.corrected_value,
            source_ids=[case.case_id],
            transformation=TransformSpec(
                kind="exact_value_mapping",
                params={
                    "mapping": {case.dirty_value: case.corrected_value},
                    "case_sensitive": True,
                },
            ),
        )
    return None


def best_case_candidate(
    cases: Iterable[RetrievedCase],
    value: Optional[str],
    context: Optional[Dict[str, Any]] = None,
) -> Optional[Candidate]:
    """Return the first in-context adaptable case candidate in retrieval order."""

    for retrieved in cases:
        if retrieved.context_status != "in_context":
            continue
        candidate = adapt_case(retrieved.case, value, context)
        if candidate is not None:
            candidate.score = retrieved.score
            return candidate
    return None


def classify_knowledge_condition(
    rule_candidate: Optional[str],
    case_candidate: Optional[str],
    has_out_of_context_case: bool,
) -> KnowledgeCondition:
    """K1--K5 source availability, computed without reference values.

    This is availability and agreement of executable candidates, not an
    independently established truth label.
    """

    if rule_candidate is not None and case_candidate is not None:
        return "K3" if rule_candidate == case_candidate else "K4"
    if rule_candidate is not None:
        return "K1"
    if case_candidate is not None:
        return "K2"
    if has_out_of_context_case:
        return "K4"
    return "K5"
