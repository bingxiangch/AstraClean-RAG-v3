"""LLM-assisted rule drafting and lightweight promotion checks.

This module implements the journal-extension promotion path:

* draft zero to five natural-language rules per attribute from validated
  corrections or a clean sample;
* ask the same selected model for a consistency check against all corrections
  and a preservation check against reviewer-confirmed correct values;
* keep the result as a candidate until a reviewer explicitly approves it.

The deterministic ``evolution.discover_candidates`` path remains available for
executable transformations.  Nothing here is automatically promoted, and
missing evidence is reported as ``unverified`` rather than as a pass.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .llm import LLMAdapter, LLMError
from .models import (
    Case,
    ConfirmedValue,
    Rule,
    RuleCandidate,
    RuleCheckReport,
    RuleCheckResult,
    RuleDraftResponse,
    ValidationCounterexample,
    utc_now,
)
from .rule_engine import normalise_column
from .store import ResearchStore

DRAFT_PROMPT_VERSION = "kb-draft.v2"
CHECK_PROMPT_VERSION = "kb-check.v1"
DRAFT_SYSTEM = "You are a data quality analyst. Respond with JSON only."


def _clean_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _draft_id(dataset: str, column: str, text: str) -> str:
    payload = "\x00".join((dataset, normalise_column(column), text.casefold()))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _as_str_list(value: object) -> List[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item).strip()]
    return []


def _rule_payloads(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = data.get("rules", [])
    if isinstance(raw, (str, dict)):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    result: List[Dict[str, Any]] = []
    seen = set()
    for item in raw:
        if isinstance(item, str):
            payload = {"text": item}
        elif isinstance(item, dict):
            payload = dict(item)
        else:
            continue
        text = _clean_text(payload.get("text") or payload.get("rule"))
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        payload["text"] = text
        payload["applicability"] = _clean_text(
            payload.get("applicability") or payload.get("conditions") or ""
        )
        payload["exceptions"] = _as_str_list(
            payload.get("exceptions") or payload.get("exception")
        )
        payload["supporting_ids"] = _as_str_list(
            payload.get("supporting_ids")
            or payload.get("support_ids")
            or payload.get("supporting_correction_ids")
        )
        result.append(payload)
    return result


def _sample_prompt(column: str, values: Sequence[str]) -> str:
    lines = "\n".join(
        f"  [S{index}] {value!r}" for index, value in enumerate(values, start=1)
    )
    return (
        f"Column: {column}\n"
        "Reviewed clean values of this column:\n"
        f"{lines}\n"
        "Propose zero to five rules that these values support, describing "
        "formats, units, ranges, allowed values and canonical forms. Do not "
        "invent conventions the values do not show. For each rule, state its "
        "applicability conditions and any exceptions. "
        'Return {"rules": [{"text": <rule text>, "applicability": <string>, '
        '"exceptions": [<string>], "supporting_ids": [<S id>]}]} '
        "(an empty list if no reliable convention can be inferred)."
    )


def _corrections_prompt(column: str, cases: Sequence[Case]) -> str:
    lines = "\n".join(
        f"  [{case.case_id}] {case.dirty_value!r} -> {case.corrected_value!r}"
        for case in cases
    )
    return (
        f"Column: {column}\n"
        "Validated corrections of this column (dirty -> correct):\n"
        f"{lines}\n"
        "Propose zero to five rules that describe the conventions these "
        "corrections share. Leave out corrections that reflect a single fact "
        "rather than a convention. For each rule, state its applicability "
        "conditions, any exceptions, and the exact quoted correction ids that "
        "support it. "
        'Return {"rules": [{"text": <rule text>, "applicability": <string>, '
        '"exceptions": [<string>], "supporting_ids": [<correction id>]}]} '
        "(an empty list if no reliable convention can be inferred)."
    )


def _consistency_prompt(
    candidate: RuleCandidate,
    cases: Sequence[Case],
    active_rules: Sequence[Rule],
) -> str:
    corr = "\n".join(
        f"  [{case.case_id}] {case.dirty_value!r} -> {case.corrected_value!r}"
        for case in cases
    ) or "  (none)"
    rules = "\n".join(
        f"  [{rule.rule_id}] {rule.description}"
        for rule in active_rules
    ) or "  (none)"
    rule = candidate.proposed_rule
    return (
        "Check a candidate data-cleaning rule for consistency.\n"
        f"Candidate rule: {rule.description}\n"
        f"Applicability: {rule.applicability_text or '(not stated)'}\n"
        f"Exceptions: {rule.exceptions or '(none)'}\n"
        "Validated corrections for this column:\n"
        f"{corr}\n"
        "Active rules for this column:\n"
        f"{rules}\n"
        "Does the candidate contradict any validated correction or active rule? "
        "A correction with the same dirty value but a different output is a "
        "counterexample. If there is not enough evidence to decide, return "
        "unverified. "
        'Return {"status":"pass|fail|unverified", '
        '"counterexample_ids":[<exact correction ids>], '
        '"conflicting_rule_ids":[<exact rule ids>], "reason":<string>}.'
    )


def _preservation_prompt(
    candidate: RuleCandidate,
    confirmed: Sequence[ConfirmedValue],
) -> str:
    values = "\n".join(
        f"  [{item.confirmation_id}] {item.value!r}"
        for item in confirmed
    ) or "  (none)"
    rule = candidate.proposed_rule
    return (
        "Check whether a candidate data-cleaning rule would change values "
        "that reviewers have confirmed as correct.\n"
        f"Candidate rule: {rule.description}\n"
        f"Applicability: {rule.applicability_text or '(not stated)'}\n"
        f"Exceptions: {rule.exceptions or '(none)'}\n"
        "Confirmed correct values for this column:\n"
        f"{values}\n"
        "If the rule would change any confirmed value, return fail and list "
        "the exact confirmation ids. If there is not enough evidence to decide, "
        "return unverified. "
        'Return {"status":"pass|fail|unverified", '
        '"changed_value_ids":[<exact confirmation ids>], "reason":<string>}.'
    )


def _parse_check(
    data: Dict[str, Any],
    allowed_ids: Sequence[str],
    *,
    key: str,
    model_id: Optional[str],
    prompt_version: str,
) -> RuleCheckResult:
    allowed = set(allowed_ids)
    status = str(data.get("status", "")).strip().lower()
    if status not in {"pass", "fail", "unverified"}:
        status = "unverified"
    selected = [
        item for item in _as_str_list(data.get(key)) if item in allowed
    ]
    conflicting = [
        item
        for item in _as_str_list(data.get("conflicting_rule_ids"))
        if item in allowed
    ]
    reason = _clean_text(data.get("reason") or data.get("detail") or "")
    if status == "pass" and (selected or conflicting):
        status = "fail"
    if status == "fail" and not selected and not conflicting:
        status = "unverified"
        reason = reason or "check returned fail without a valid counterexample"
    counterexamples = [
        ValidationCounterexample(
            case_id=item,
            dirty_value="",
            kind="rule_check_counterexample",
            detail=reason,
        )
        for item in selected
    ]
    return RuleCheckResult(
        status=status,  # type: ignore[arg-type]
        reason=reason,
        checked_ids=list(allowed_ids),
        counterexample_ids=selected,
        counterexamples=counterexamples,
        conflicting_rule_ids=conflicting,
        model_id=model_id,
        prompt_version=prompt_version,
        details={"raw": data},
    )


async def run_candidate_checks(
    store: ResearchStore,
    candidate: RuleCandidate,
    adapter: LLMAdapter,
) -> RuleCheckReport:
    """Run consistency and preservation checks; never invent a pass."""

    rule = candidate.proposed_rule
    dataset = rule.dataset_scope
    column = rule.column
    cases = store.list_cases(dataset=dataset, column=column, status="active")
    active_rules = [
        item
        for item in store.list_rules(
            dataset=dataset, column=column, status="active"
        )
        if item.rule_id != rule.rule_id
    ]
    confirmed = store.list_confirmed_values(
        dataset=dataset, column=column, status="active"
    )

    if cases or active_rules:
        try:
            result = await adapter.generate_json(
                _consistency_prompt(candidate, cases, active_rules),
                ["status"],
                prompt_version=CHECK_PROMPT_VERSION,
            )
            consistency = _parse_check(
                result.data,
                [case.case_id for case in cases]
                + [item.rule_id for item in active_rules],
                key="counterexample_ids",
                model_id=adapter.model_id,
                prompt_version=CHECK_PROMPT_VERSION,
            )
            if not cases:
                consistency.status = "unverified"
                consistency.reason = (
                    consistency.reason
                    or "no validated corrections available for consistency"
                )
        except LLMError as exc:
            consistency = RuleCheckResult(
                status="unverified",
                reason=f"consistency check failed: {exc}",
                checked_ids=[case.case_id for case in cases],
                model_id=adapter.model_id,
                prompt_version=CHECK_PROMPT_VERSION,
            )
    else:
        consistency = RuleCheckResult(
            status="unverified",
            reason="no validated corrections or active rules available",
            model_id=adapter.model_id,
            prompt_version=CHECK_PROMPT_VERSION,
        )

    if confirmed:
        try:
            result = await adapter.generate_json(
                _preservation_prompt(candidate, confirmed),
                ["status"],
                prompt_version=CHECK_PROMPT_VERSION,
            )
            preservation = _parse_check(
                result.data,
                [item.confirmation_id for item in confirmed],
                key="changed_value_ids",
                model_id=adapter.model_id,
                prompt_version=CHECK_PROMPT_VERSION,
            )
        except LLMError as exc:
            preservation = RuleCheckResult(
                status="unverified",
                reason=f"preservation check failed: {exc}",
                checked_ids=[item.confirmation_id for item in confirmed],
                model_id=adapter.model_id,
                prompt_version=CHECK_PROMPT_VERSION,
            )
    else:
        preservation = RuleCheckResult(
            status="unverified",
            reason="no confirmed correct values available",
            model_id=adapter.model_id,
            prompt_version=CHECK_PROMPT_VERSION,
        )

    return RuleCheckReport(
        consistency=consistency,
        preservation=preservation,
        model_id=adapter.model_id,
        prompt_version=CHECK_PROMPT_VERSION,
    )


def _candidate_from_payload(
    *,
    dataset: str,
    column: str,
    payload: Dict[str, Any],
    source: str,
    origin: str,
    support_ids: Sequence[str],
    distinct_dirty_values: int,
    adapter: LLMAdapter,
    support_values: Optional[Sequence[str]] = None,
) -> RuleCandidate:
    text = _clean_text(payload.get("text"))
    digest = _draft_id(dataset, column, text)
    rule = Rule(
        rule_id=f"draft-rule-{digest}",
        column=column,
        dataset_scope=dataset,
        description=text,
        rule_type="textual",
        origin=origin,  # type: ignore[arg-type]
        status="candidate",
        applicability_text=_clean_text(payload.get("applicability")),
        exceptions=_as_str_list(payload.get("exceptions")),
        support_case_ids=list(support_ids),
        provenance=[
            {"case_id": case_id, "source": "llm_draft_support"}
            for case_id in support_ids
        ],
        metadata={
            "source": "llm_draft",
            "source_type": source,
            "model_id": adapter.model_id,
            "prompt_version": DRAFT_PROMPT_VERSION,
            "support_values": list(support_values or []),
        },
    )
    return RuleCandidate(
        candidate_id=f"draft-candidate-{digest}",
        proposed_rule=rule,
        status="candidate",
        support_case_ids=list(support_ids),
        distinct_dirty_values=distinct_dirty_values,
    )


def _existing_descriptions(
    store: ResearchStore, dataset: str, column: str
) -> set:
    return {
        item.description.strip().casefold()
        for item in store.list_rules(dataset=dataset, column=column)
        if item.description
    } | {
        item.proposed_rule.description.strip().casefold()
        for item in store.list_candidates(dataset=dataset, column=column)
        if item.proposed_rule.description
    }


async def _persist_payloads(
    store: ResearchStore,
    *,
    dataset: str,
    column: str,
    payloads: Sequence[Dict[str, Any]],
    source: str,
    origin: str,
    support_by_id: Dict[str, Any],
    adapter: LLMAdapter,
    actor: str,
    run_checks: bool,
    support_values: Optional[Sequence[str]] = None,
) -> List[RuleCandidate]:
    existing = _existing_descriptions(store, dataset, column)
    drafted: List[RuleCandidate] = []
    for payload in payloads:
        text = _clean_text(payload.get("text"))
        if not text or text.casefold() in existing:
            continue
        requested = [
            item
            for item in _as_str_list(payload.get("supporting_ids"))
            if item in support_by_id
        ]
        if not requested:
            requested = list(support_by_id)
        candidate = _candidate_from_payload(
            dataset=dataset,
            column=column,
            payload=payload,
            source=source,
            origin=origin,
            support_ids=requested,
            distinct_dirty_values=len(
                {
                    _clean_text(
                        getattr(support_by_id.get(item), "dirty_value", item)
                    ).casefold()
                    for item in requested
                }
            ),
            adapter=adapter,
            support_values=support_values,
        )
        if run_checks:
            candidate.checks = await run_candidate_checks(store, candidate, adapter)
        store.save_candidate(candidate, actor=actor, action="draft")
        existing.add(text.casefold())
        drafted.append(candidate)
    return drafted


async def draft_rule_candidates(
    store: ResearchStore,
    *,
    dataset: str,
    column: Optional[str] = None,
    source: str = "corrections",
    adapter: LLMAdapter,
    max_rules_per_column: int = 5,
    max_values_per_column: int = 50,
    run_checks: bool = True,
    actor: str = "system",
) -> RuleDraftResponse:
    """Draft textual rules from validated CL corrections."""

    cases = store.list_cases(dataset=dataset, status="active")
    if source == "clean_sample":
        values_by_column: Dict[str, List[str]] = defaultdict(list)
        for case in cases:
            if case.status == "active" and _clean_text(case.corrected_value):
                values_by_column[case.column].append(case.corrected_value)
        if column:
            target = normalise_column(column)
            values_by_column = {
                key: value
                for key, value in values_by_column.items()
                if normalise_column(key) == target
            }
        return await draft_rule_candidates_from_values(
            store,
            dataset=dataset,
            values_by_column=dict(values_by_column),
            adapter=adapter,
            max_rules_per_column=max_rules_per_column,
            run_checks=run_checks,
            actor=actor,
        )
    grouped: Dict[str, List[Case]] = defaultdict(list)
    for case in cases:
        if case.status != "active":
            continue
        if _clean_text(case.dirty_value) == _clean_text(case.corrected_value):
            continue
        grouped[normalise_column(case.column)].append(case)
    if column:
        target = normalise_column(column)
        grouped = {
            key: value for key, value in grouped.items() if key == target
        }
    if not grouped:
        return RuleDraftResponse(
            dataset=dataset,
            source=source,
            model_id=adapter.model_id,
            prompt_version=DRAFT_PROMPT_VERSION,
            notes=[
                "No active correction cases were available; add or import CL "
                "cases before drafting rules."
            ],
        )

    max_rules = min(5, max(1, int(max_rules_per_column)))
    max_values = min(200, max(1, int(max_values_per_column)))
    drafted: List[RuleCandidate] = []
    for column_key, column_cases in sorted(grouped.items()):
        selected = column_cases[:max_values]
        column = selected[0].column
        try:
            result = await adapter.generate_json(
                _corrections_prompt(column, selected),
                ["rules"],
                temperature=0.0,
                max_tokens=700,
                prompt_version=DRAFT_PROMPT_VERSION,
            )
        except LLMError:
            continue
        payloads = _rule_payloads(result.data)[:max_rules]
        support_by_id = {case.case_id: case for case in selected}
        drafted.extend(
            await _persist_payloads(
                store,
                dataset=dataset,
                column=column,
                payloads=payloads,
                source="corrections",
                origin="correction",
                support_by_id=support_by_id,
                adapter=adapter,
                actor=actor,
                run_checks=run_checks,
            )
        )
    return RuleDraftResponse(
        dataset=dataset,
        source="corrections",
        model_id=adapter.model_id,
        prompt_version=DRAFT_PROMPT_VERSION,
        candidates=drafted,
        notes=[] if drafted else ["The model did not propose new rules."],
    )


async def draft_rule_candidates_from_values(
    store: ResearchStore,
    *,
    dataset: str,
    values_by_column: Dict[str, List[str]],
    adapter: LLMAdapter,
    max_rules_per_column: int = 5,
    run_checks: bool = True,
    actor: str = "system",
) -> RuleDraftResponse:
    """Draft textual rules from an uploaded clean sample."""

    max_rules = min(5, max(1, int(max_rules_per_column)))
    drafted: List[RuleCandidate] = []
    for column, values in sorted(values_by_column.items()):
        clean_values = [str(value) for value in values if _clean_text(value)]
        if not clean_values:
            continue
        try:
            result = await adapter.generate_json(
                _sample_prompt(column, clean_values),
                ["rules"],
                temperature=0.0,
                max_tokens=700,
                prompt_version=DRAFT_PROMPT_VERSION,
            )
        except LLMError:
            continue
        payloads = _rule_payloads(result.data)[:max_rules]
        support_ids = [f"S{index}" for index in range(1, len(clean_values) + 1)]
        support_by_id = {
            f"S{index}": value
            for index, value in enumerate(clean_values, start=1)
        }
        drafted.extend(
            await _persist_payloads(
                store,
                dataset=dataset,
                column=column,
                payloads=payloads,
                source="clean_sample",
                origin="clean_sample",
                support_by_id=support_by_id,
                adapter=adapter,
                actor=actor,
                run_checks=run_checks,
                support_values=clean_values,
            )
        )
    return RuleDraftResponse(
        dataset=dataset,
        source="clean_sample",
        model_id=adapter.model_id,
        prompt_version=DRAFT_PROMPT_VERSION,
        candidates=drafted,
        notes=[] if drafted else ["The model did not propose new rules."],
    )


async def recheck_candidate(
    store: ResearchStore,
    candidate_id: str,
    adapter: LLMAdapter,
    *,
    actor: str = "reviewer",
) -> RuleCandidate:
    candidate = store.get_candidate(candidate_id)
    if candidate is None:
        raise KeyError(candidate_id)
    candidate.checks = await run_candidate_checks(store, candidate, adapter)
    if candidate.status in {"candidate", "unverified"}:
        if candidate.checks.consistency.status == "fail":
            candidate.status = "candidate"
        elif (
            candidate.checks.consistency.status == "unverified"
            or candidate.checks.preservation.status == "unverified"
        ):
            candidate.status = "candidate"
    store.save_candidate(candidate, actor=actor, action="check")
    return candidate


async def edit_candidate(
    store: ResearchStore,
    candidate_id: str,
    *,
    description: Optional[str] = None,
    applicability_text: Optional[str] = None,
    exceptions: Optional[List[str]] = None,
    adapter: LLMAdapter,
    actor: str = "reviewer",
    reason: Optional[str] = None,
) -> RuleCandidate:
    candidate = store.get_candidate(candidate_id)
    if candidate is None:
        raise KeyError(candidate_id)
    if candidate.status == "promoted":
        raise ValueError("promoted candidates cannot be edited")
    rule = candidate.proposed_rule
    history = list(rule.metadata.get("edit_history") or [])
    history.append({"rule": rule.model_dump(mode="json"), "reason": reason or ""})
    rule.metadata["edit_history"] = history
    if description is not None:
        rule.description = description.strip()
    if applicability_text is not None:
        rule.applicability_text = applicability_text.strip()
    if exceptions is not None:
        rule.exceptions = [str(item).strip() for item in exceptions if str(item).strip()]
    candidate.proposed_rule = rule
    candidate.checks = await run_candidate_checks(store, candidate, adapter)
    candidate.status = "candidate"
    store.save_candidate(candidate, actor=actor, action="edit")
    return candidate


def defer_candidate(
    store: ResearchStore,
    candidate_id: str,
    *,
    actor: str = "reviewer",
    reason: Optional[str] = None,
) -> RuleCandidate:
    candidate = store.get_candidate(candidate_id)
    if candidate is None:
        raise KeyError(candidate_id)
    if candidate.status == "promoted":
        raise ValueError("promoted candidates cannot be deferred")
    candidate.status = "deferred"
    candidate.deferred_reason = reason
    store.save_candidate(candidate, actor=actor, action="defer")
    return candidate


async def recheck_rule_counterexamples(
    store: ResearchStore,
    rule_id: str,
    adapter: LLMAdapter,
    *,
    actor: str = "reviewer",
) -> Rule:
    """Recheck a promoted textual rule against the current CL.

    A reviewer-triggered action (no automatic LLM call on every feedback).
    Counterexamples are stored in rule metadata; repeated contradictions
    disable the rule pending review.
    """

    rule = store.get_rule(rule_id)
    if rule is None:
        raise KeyError(rule_id)
    cases = store.list_cases(
        dataset=rule.dataset_scope, column=rule.column, status="active"
    )
    if not cases:
        return rule
    candidate = RuleCandidate(
        candidate_id=f"counterexample-check-{rule.rule_id}",
        proposed_rule=rule,
        status="candidate",
    )
    checks = await run_candidate_checks(store, candidate, adapter)
    consistency = checks.consistency
    if consistency.status != "fail":
        return rule
    metadata = dict(rule.metadata or {})
    existing = {
        item.get("case_id") for item in metadata.get("counterexamples", [])
        if isinstance(item, dict)
    }
    counterexamples = list(metadata.get("counterexamples", []))
    for case_id in consistency.counterexample_ids:
        if case_id in existing:
            continue
        counterexamples.append(
            {
                "case_id": case_id,
                "reason": consistency.reason,
                "checked_at": utc_now().isoformat(),
                "source": "textual_rule_recheck",
            }
        )
    metadata["counterexamples"] = counterexamples
    metadata["last_counterexample_check"] = checks.model_dump(mode="json")
    support = len(rule.support_case_ids) or len(rule.provenance) or 1
    if len(counterexamples) >= 3 and len(counterexamples) > 0.2 * support:
        rule.status = "disabled"
        metadata["disabled_reason"] = (
            f"{len(counterexamples)} counterexamples exceed 20% of support "
            f"({support})"
        )
    rule.metadata = metadata
    store.save_rule(rule, actor=actor, action="counterexample_recheck")
    return rule


__all__ = [
    "CHECK_PROMPT_VERSION",
    "DRAFT_PROMPT_VERSION",
    "defer_candidate",
    "draft_rule_candidates",
    "draft_rule_candidates_from_values",
    "edit_candidate",
    "recheck_candidate",
    "recheck_rule_counterexamples",
    "run_candidate_checks",
]
