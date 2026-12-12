"""Rule/case orchestration strategies.

Three strategies share the same retrieved knowledge pools, the same model
configuration and the same output contract ``(primary, alternatives,
routing)``:

* ``sequential`` -- certified executable rules first, LLM fallback.
* ``parallel`` -- a reconstruction of the historical conference repair +
  mediation flow, preserved as a baseline.
* ``role_aware`` -- rule/case evidence proposes, both support channels are
  verified independently, and routing accounts for semantic risk.

``evidence_parallel`` is a separately labelled evidence-level control, not the
conference baseline.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from pydantic import Field

from .llm import LLMAdapter, LLMConfigurationError, LLMError
from .models import (
    Candidate,
    Cell,
    KnowledgeCondition,
    LLMResponse,
    MediationProfile,
    ResearchModel,
    RetrievedKnowledge,
    Rule,
    RuleExecution,
    StrategyInfo,
    StrategyOutcome,
)
from .rule_engine import (
    best_case_candidate,
    check_output_constraints,
    classify_knowledge_condition,
    execute_rules,
    rule_applies_to_cell,
    rule_is_certified,
)
from .verification import RepairVerifier

REPAIR_PROMPT_VERSION = "research-repair.v1"
CONFERENCE_MEDIATION_PROMPT_VERSION = "conference-mediation.v1"
CONFERENCE_HISTORICAL_PROMPT_VERSION = "conference-historical.v1"
EVIDENCE_PARALLEL_PROMPT_VERSION = "evidence-parallel.v1"
MEDIATION_PROMPT_VERSION = "astraclean-mediation.v1"
MEDIATION_RETRY_PROMPT_VERSION = "astraclean-mediation-retry.v1"
DEFAULT_STRATEGY = "mediation"


class CandidateSet(ResearchModel):
    applicable_rules: List[Rule] = Field(default_factory=list)
    rule_execution: RuleExecution = Field(
        default_factory=lambda: RuleExecution(status="not_applicable")
    )
    rule_candidate: Optional[str] = None
    case_candidate: Optional[Candidate] = None
    knowledge_condition: KnowledgeCondition = "K5"
    out_of_context_case_ids: List[str] = Field(default_factory=list)
    # True when every machine-checkable applicable rule already accepts the
    # observed value, so no repair is needed. This is a deterministic signal:
    # it uses executable no-op results and declared output constraints only.
    observed_compliant: bool = False


def _rule_accepts_observed_value(
    rule: Rule, value: str, execution: RuleExecution
) -> Optional[bool]:
    """Return whether one rule accepts the value, or None if it is not checkable."""

    checkable = False
    accepted = True
    result = next(
        (item for item in execution.results if item.rule_id == rule.rule_id), None
    )
    if rule.transformation is not None:
        checkable = True
        if not (
            result is not None
            and result.status == "not_applicable"
            and result.details.get("reason") in {"already_valid", "unchanged"}
        ):
            accepted = False
    if rule.output_constraints is not None:
        checkable = True
        checks = check_output_constraints(rule, value)
        if not checks or any(check.status != "pass" for check in checks):
            accepted = False
    return accepted if checkable else None


def observed_value_complies(
    rules: Sequence[Rule], value: Optional[str], execution: RuleExecution
) -> bool:
    """True when the observed value passes every machine-checkable rule.

    At least one rule must be checkable. Textual rules without output
    constraints cannot be evaluated here and are ignored.
    """

    if value is None or str(value).strip() == "":
        return False
    text = str(value)
    checked = False
    for rule in rules:
        accepted = _rule_accepts_observed_value(rule, text, execution)
        if accepted is None:
            continue
        checked = True
        if not accepted:
            return False
    return checked


def compute_candidate_set(cell: Cell, knowledge: RetrievedKnowledge) -> CandidateSet:
    """Compute deterministic candidates without any reference value."""

    applicable_rules = [
        retrieved.rule
        for retrieved in knowledge.rules
        if rule_applies_to_cell(retrieved.rule, cell)
    ]
    execution = execute_rules(
        applicable_rules,
        cell.value,
        cell.context,
        column=cell.column,
        dataset=cell.dataset,
        policy_version=cell.policy_version,
    )
    rule_candidate = (
        execution.value if execution.status == "applied" else None
    )
    case_candidate = best_case_candidate(knowledge.cases, cell.value, cell.context)
    out_of_context_ids = [
        retrieved.case.case_id
        for retrieved in knowledge.cases
        if retrieved.context_status == "out_of_context"
    ]
    only_out_of_context = bool(out_of_context_ids) and case_candidate is None
    condition = classify_knowledge_condition(
        rule_candidate,
        case_candidate.value if case_candidate is not None else None,
        only_out_of_context,
    )
    # Only claim "unchanged" when nothing proposes a different value: a
    # one-off instruction or a matching correction overrides the deterministic
    # compliance signal.
    observed_compliant = bool(
        cell.instruction is None
        and rule_candidate is None
        and case_candidate is None
        and observed_value_complies(applicable_rules, cell.value, execution)
    )
    return CandidateSet(
        applicable_rules=applicable_rules,
        rule_execution=execution,
        rule_candidate=rule_candidate,
        case_candidate=case_candidate,
        knowledge_condition=condition,
        out_of_context_case_ids=out_of_context_ids,
        observed_compliant=observed_compliant,
    )


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def _format_rules(rules: Sequence[Rule]) -> str:
    if not rules:
        return "  (none)"
    lines = []
    for rule in rules:
        suffix = ""
        if rule.transformation is not None:
            suffix = f" [executable: {rule.transformation.kind}]"
        description = rule.description or "(no textual description)"
        lines.append(f"  {rule.rule_id}: {description}{suffix}")
    return "\n".join(lines)


def _format_cases(knowledge: RetrievedKnowledge) -> str:
    if not knowledge.cases:
        return "  (none)"
    lines = []
    for retrieved in knowledge.cases:
        case = retrieved.case
        label = retrieved.context_status
        if label == "out_of_context":
            label = "out-of-context"
        elif label == "unknown":
            label = "context-unknown"
        lines.append(
            f"  {case.case_id}: '{case.dirty_value}' -> '{case.corrected_value}' "
            f"(similarity {retrieved.score:.3f}, {label})"
        )
    return "\n".join(lines)


def build_repair_prompt(
    cell: Cell,
    knowledge: RetrievedKnowledge,
    candidates: CandidateSet,
    *,
    violations: Optional[Sequence[str]] = None,
    previous_candidate: Optional[str] = None,
) -> str:
    """Repair prompt from the journal protocol appendix."""

    row_context = json.dumps(cell.context or {}, sort_keys=True, ensure_ascii=False)
    value = "" if cell.value is None else str(cell.value)
    instruction = (cell.instruction or "").strip()
    rule_candidate = candidates.rule_candidate or ""
    case_candidate = (
        candidates.case_candidate.value if candidates.case_candidate is not None else ""
    )
    prompt = (
        "You repair one cell of a table according to the data owner's conventions.\n"
        f"Column: {cell.column}\n"
        f"Value: {value}\n"
        f"Row context: {row_context}\n"
    )
    if instruction:
        prompt += f"Target policy / instruction: {instruction}\n"
    prompt += (
        "Rules that apply to this column (may be empty):\n"
        f"{_format_rules(candidates.applicable_rules)}\n"
        "Validated past corrections (may be empty; out-of-context cases are "
        "labelled and must not be treated as direct evidence):\n"
        f"{_format_cases(knowledge)}\n"
        "Deterministic candidates (may be empty): "
        f"rule: {rule_candidate or '(none)'}  "
        f"case: {case_candidate or '(none)'}\n"
    )
    if violations:
        prompt += (
            "Your previous proposal"
            + (f" '{previous_candidate}'" if previous_candidate else "")
            + " violated these checks:\n"
            + "\n".join(f"- {violation}" for violation in violations)
            + "\nRevise the repair so that it satisfies the applicable constraints.\n"
        )
    prompt += (
        "Return STRICT JSON only, exactly one object:\n"
        '{"repair": <string or null>, "evidence": [<exact quoted rule/case id>, ...]}\n'
        "The evidence array must contain only exact quoted IDs copied from the "
        "lists above, for example [\"rule-id\"]. Use [] when no evidence is "
        "applicable. No markdown fences and no explanation."
    )
    return prompt


def _mediation_prompt(
    cell: Cell,
    sources_info: Dict[str, Dict[str, Any]],
) -> str:
    """The conference mediator prompt, kept behaviourally compatible."""

    evidence_parts = []
    for source_type, info in sources_info.items():
        evidence_parts.append(
            f"- {source_type.upper()}: Value: {info['value']}, "
            f"Score: {info['score']:.3f}, Source: {info['source']}"
        )
    evidence_context = "\n".join(evidence_parts)
    dirty_context = (
        f"Original dirty value: {cell.value}" if cell.value is not None else ""
    )
    return f"""You are a data cleaning mediator. Analyze these different repair suggestions from multiple sources and determine if they are aligned or conflicting.

{evidence_context}
{dirty_context}

Analyze:
1. Are the suggested values semantically equivalent or referring to the same thing?
2. Consider:
   - Exact matches
   - Semantic similarity (e.g., "John" vs "Jon", different date formats)
   - Data quality indicators (trust scores)
   - Source reliability (History Log vs Domain KB)

3. If there is a CONFLICT:
   - Identify which source is more likely correct based on scores and plausibility
   - Explain why the conflicting value might be an outlier or error
   - Provide a practical suggestion for the user

Provide your response in JSON format:
{{
    "mode": "aligned" or "conflict",
    "decision": "the suggested value" or "detailed conflict summary",
    "reasoning": "For conflicts: explain if this might be an outlier/error, which value is more plausible and why. For aligned: brief confirmation.",
    "confidence": 0.0 to 1.0
}}

Only respond with valid JSON, no additional text."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _conference_context(knowledge: RetrievedKnowledge, limit: int = 3) -> List[str]:
    context: List[str] = []
    for retrieved in knowledge.rules:
        context.append(
            f"column: {retrieved.rule.column} | rule: {retrieved.rule.description}"
        )
    for retrieved in knowledge.cases:
        context.append(
            f"Repair log | table: {retrieved.case.dataset_scope or ''} | "
            f"column: {retrieved.case.column} | "
            f"change '{retrieved.case.dirty_value}' -> '{retrieved.case.corrected_value}'"
        )
    return context[:limit]


def build_conference_repair_prompt(cell: Cell, knowledge: RetrievedKnowledge) -> str:
    """Original conference-style cell prompt: value + guidance + evidence context."""

    guidance = (
        (cell.instruction or "").strip()
        or cell.context.get("__guidance")
        or "Clean or impute the value according to the rule."
    )
    payload = {
        "value": "" if cell.value is None else str(cell.value),
        "guidance": guidance,
        "context": _conference_context(knowledge),
    }
    system = (
        "You are a data-cleaning assistant.\n"
        "Input JSON has: value, guidance, context.\n"
        "- guidance tells how to clean.\n"
        "- context gives examples of dirty→clean.\n"
        "- Use both to clean the value.\n"
        "Return STRICT JSON on ONE line using DOUBLE quotes exactly as:\n"
        '{"value": <cleaned_value>, "table_name": "", "row_number": "", '
        '"object_id": ""}\n'
        "No extra text."
    )
    return system + "\n\n" + json.dumps(payload, ensure_ascii=False)


def build_evidence_parallel_prompt(
    cell: Cell, knowledge: RetrievedKnowledge, candidates: CandidateSet
) -> str:
    """New control: both sources in one prompt regardless of executability."""

    return (
        build_repair_prompt(cell, knowledge, candidates)
        + "\nTreat DKB rules and CL cases as two independent evidence sources. "
        "If they disagree, include a short \"conflict_summary\"; otherwise use an "
        "empty string. Keep the required \"repair\" and \"evidence\" fields."
    )


def _mediation_severity(sources: Dict[str, Dict[str, Any]], mode: str) -> str:
    if mode == "aligned":
        return "none"
    scores = [source.get("score", 0.0) for source in sources.values()]
    diff = max(scores) - min(scores) if scores else 0.0
    if diff > 0.5:
        return "high"
    if diff > 0.2:
        return "medium"
    return "low"


def _fallback_mediation(
    sources: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    values = [source["value"] for source in sources.values()]
    aligned = len(set(values)) == 1
    return {
        "mode": "aligned" if aligned else "conflict",
        "decision": values[0] if aligned else "sources disagree",
        "reasoning": "Fallback simple analysis",
        "confidence": 0.5,
        "severity": _mediation_severity(sources, "aligned" if aligned else "conflict"),
        "sources": sources,
    }


def _normalise_primary(data: Dict[str, Any]) -> Optional[str]:
    value = data.get("repair")
    if value is None:
        return None
    if isinstance(value, str):
        return value if value != "" else None
    return str(value)


def _evidence_ids(data: Dict[str, Any]) -> List[str]:
    value = data.get("evidence", [])
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = []
    return [str(item).strip() for item in items if str(item).strip()]


def _alternatives(candidates: CandidateSet, primary: Optional[str]) -> List[str]:
    values: List[str] = []
    if candidates.rule_candidate is not None:
        values.append(candidates.rule_candidate)
    if candidates.case_candidate is not None:
        values.append(candidates.case_candidate.value)
    unique: List[str] = []
    for value in values:
        if value != primary and value not in unique:
            unique.append(value)
    return unique


def _score_for(knowledge: RetrievedKnowledge, identifiers: Sequence[str]) -> float:
    scores = [
        knowledge.trace.scores.get(identifier, 0.0) for identifier in identifiers
    ]
    return max(scores) if scores else 0.0


# ---------------------------------------------------------------------------
# Journal three-state mediation
# ---------------------------------------------------------------------------


def build_mediation_prompt(cell: Cell, knowledge: RetrievedKnowledge) -> str:
    """Paper Appendix prompt with explicit aligned/conflicting/insufficient states."""

    value = "" if cell.value is None else str(cell.value)
    context_lines = "\n".join(
        f"  {key}: {value}"
        for key, value in (cell.context or {}).items()
    ) or "  (none)"
    rules = "\n".join(
        f"  [R{index}] {item.rule.description}"
        for index, item in enumerate(knowledge.rules, start=1)
    ) or "  (none)"
    cases = "\n".join(
        f"  [C{index}] {item.case.dirty_value!r} -> {item.case.corrected_value!r} "
        f"({item.context_status})"
        for index, item in enumerate(knowledge.cases, start=1)
    ) or "  (none)"
    candidates = compute_candidate_set(cell, knowledge)
    rule_candidate = candidates.rule_candidate or "(none)"
    case_candidate = (
        candidates.case_candidate.value
        if candidates.case_candidate is not None
        else "(none)"
    )
    instruction_line = (
        f"Target policy / instruction for this run: {cell.instruction}\n"
        if cell.instruction
        else ""
    )
    return (
        "You are a data cleaning assistant. You repair one cell of a table at a time.\n"
        "Respond with JSON only.\n\n"
        f"Column: {cell.column}\n"
        f"Flagged value: \"{value}\"   (an empty value means the value is missing)\n"
        "Other values in the same record:\n"
        f"{context_lines}\n"
        f"{instruction_line}"
        "Domain rules for this column:\n"
        f"{rules}\n"
        "Previously validated corrections in this column:\n"
        f"{cases}\n"
        f"Deterministic evidence candidates (may be empty): rule: {rule_candidate}  case: {case_candidate}\n"
        "Step 1 - compliance check. Decide whether the flagged value already\n"
        "satisfies every domain rule for this column exactly as written. If it\n"
        "does, no repair is needed: return \"mode\": \"aligned\" and set \"repair\"\n"
        "to the flagged value unchanged. Do not propose a different spelling or a\n"
        "missing suffix that the rules do not require.\n"
        "Step 2 - otherwise, use the rules and corrections as evidence. State\n"
        "whether they support one repair (aligned), suggest different repairs for\n"
        "this flagged value (conflicting), or are not relevant to this cell\n"
        "(insufficient). A validated correction with the same dirty value as the\n"
        "flagged value is relevant evidence and should not be reported as\n"
        "insufficient without checking it. Corrections for other values are\n"
        "examples of the convention, not a conflict for this cell.\n"
        "Return strict JSON with exactly these keys:\n"
        '{"mode": "aligned"|"conflicting"|"insufficient", '
        '"repair": <string or null>, '
        '"evidence": [<exact quoted rule/case id>, ...], '        '"justification": <string>, '
        '"dkb_interpretation": <string or null>, '
        '"cl_pattern": <string or null>, '
        '"disagreement": <string or null>}\n'
        "For aligned, \"repair\" is required and may be identical to the flagged\n"
        "value. For conflicting, do not choose a source or a repair;\n"
        "\"disagreement\" must name the different repairs. For insufficient, you\n"
        "may propose a repair but it will be marked unsupported. Cite the evidence\n"
        "labels R1/C1 or the exact ids; never invent evidence ids."
    )


def build_repair_retry_prompt(cell: Cell, knowledge: RetrievedKnowledge) -> str:
    """Focused repair prompt used when a mediator's conflict claim is invalid.

    Weaker local models sometimes label unrelated corrections as conflicts and
    therefore return ``repair: null``. This retry asks only for one repaired
    value after stating that a conflict requires a matching dirty value.
    """

    value = "" if cell.value is None else str(cell.value)
    context_lines = "\n".join(
        f"  {key}: {item}"
        for key, item in (cell.context or {}).items()
    ) or "  (none)"
    rules = "\n".join(
        f"  [R{index}] {item.rule.description}"
        for index, item in enumerate(knowledge.rules, start=1)
    ) or "  (none)"
    cases = "\n".join(
        f"  [C{index}] {item.case.dirty_value!r} -> {item.case.corrected_value!r}"
        for index, item in enumerate(knowledge.cases, start=1)
    ) or "  (none)"
    instruction_line = (
        f"Target policy / instruction for this run: {cell.instruction}\n"
        if cell.instruction
        else ""
    )
    return (
        "You repair one cell of a table. Respond with JSON only.\n\n"
        f"Column: {cell.column}\n"
        f"Flagged value: \"{value}\"   (an empty value means the value is missing)\n"
        "Other values in the same record:\n"
        f"{context_lines}\n"
        f"{instruction_line}"
        "Domain rules for this column:\n"
        f"{rules}\n"
        "Previously validated corrections in this column:\n"
        f"{cases}\n"
        "Corrections are examples of the convention, not conflicts. A correction "
        "only conflicts if it has the SAME dirty value as the flagged value and "
        "gives a different repair. If the flagged value already satisfies the "
        "rules and no correction for this exact value disagrees, keep it "
        "unchanged.\n"
        "Apply the rules literally. Preserve the original word order; only "
        "expand abbreviations and fix capitalization. Do not return the flagged "
        "value unchanged when it contains an abbreviation that the rules expand.\n"
        'Example: if the rule requires full street-type words and the flagged '
        'value is "Main Rd", return {"repair": "Main Road"}; do not keep '
        '"Main Rd" unchanged.\n'
        'Return strict JSON with exactly one key: {"repair": <string>}. '
        "Return the one repaired value; use the flagged value unchanged only "
        "when it satisfies every rule."
    )


def parse_mediation_profile(
    data: Dict[str, Any],
    knowledge: RetrievedKnowledge,
    *,
    model_id: Optional[str],
    prompt_version: str = MEDIATION_PROMPT_VERSION,
) -> MediationProfile:
    """Normalize a mediator response without silently converting it to aligned."""

    label_to_id: Dict[str, str] = {}
    for index, item in enumerate(knowledge.rules, start=1):
        label_to_id[f"R{index}"] = item.rule.rule_id
    for index, item in enumerate(knowledge.cases, start=1):
        label_to_id[f"C{index}"] = item.case.case_id
    allowed = set(label_to_id) | set(label_to_id.values())
    allowed |= {f"rule:{item.rule.rule_id}" for item in knowledge.rules}
    allowed |= {f"case:{item.case.case_id}" for item in knowledge.cases}
    evidence_ids = []
    for evidence_id in _evidence_ids(data):
        if evidence_id in label_to_id:
            evidence_ids.append(label_to_id[evidence_id])
        elif evidence_id in allowed:
            evidence_ids.append(evidence_id)
    mode = str(data.get("mode", "")).strip().lower()
    repair = _normalise_primary(data)
    justification = str(
        data.get("justification")
        or data.get("reasoning")
        or data.get("decision")
        or ""
    ).strip()
    dkb_interpretation = data.get("dkb_interpretation")
    cl_pattern = data.get("cl_pattern")
    disagreement = data.get("disagreement")

    if mode == "aligned":
        if repair is None:
            state = "insufficient"
            unsupported = True
            justification = justification or "aligned response contained no repair"
        else:
            state = "aligned"
            unsupported = False
    elif mode == "conflicting":
        state = "conflicting"
        repair = None
        unsupported = False
    elif mode == "insufficient":
        state = "insufficient"
        unsupported = True
    else:
        state = "insufficient"
        unsupported = True
        justification = (
            justification or f"invalid mediation mode: {mode or '(missing)'}"
        )

    if state == "conflicting":
        repair = None
    return MediationProfile(
        state=state,  # type: ignore[arg-type]
        repair=repair,
        justification=justification,
        evidence_ids=evidence_ids,
        dkb_interpretation=(
            str(dkb_interpretation) if dkb_interpretation is not None else None
        ),
        cl_pattern=str(cl_pattern) if cl_pattern is not None else None,
        disagreement=str(disagreement) if disagreement is not None else None,
        unsupported=unsupported,
        model_id=model_id,
        prompt_version=prompt_version,
        raw=dict(data),
    )


class BaseStrategy:
    name = "base"
    requires_llm = True
    description = ""

    def __init__(self, verifier: Optional[RepairVerifier] = None):
        self.verifier = verifier or RepairVerifier()

    async def process(
        self,
        cell: Cell,
        knowledge: RetrievedKnowledge,
        model: Optional[LLMAdapter],
    ) -> StrategyOutcome:
        raise NotImplementedError


class MediationStrategy(BaseStrategy):
    """Journal workflow: one mediation call with three evidence states."""

    name = "mediation"
    requires_llm = True
    description = (
        "Dual-source evidence mediation with aligned, conflicting and "
        "insufficient states; conflicting evidence is left to the reviewer."
    )

    async def process(
        self,
        cell: Cell,
        knowledge: RetrievedKnowledge,
        model: Optional[LLMAdapter],
    ) -> StrategyOutcome:
        candidates = compute_candidate_set(cell, knowledge)
        if candidates.observed_compliant:
            profile = MediationProfile(
                state="aligned",
                repair=str(cell.value),
                justification=(
                    "The flagged value already satisfies the machine-checkable "
                    "domain rules for this column; no change is needed."
                ),
                prompt_version=MEDIATION_PROMPT_VERSION,
            )
            verification = self.verifier.verify(
                cell,
                str(cell.value),
                knowledge,
                evidence_ids=profile.evidence_ids,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
            )
            return StrategyOutcome(
                primary=str(cell.value),
                alternatives=_alternatives(candidates, str(cell.value)),
                routing_decision="suggest",
                decision_reason="already_valid",
                verification=verification,
                mediation=profile.model_dump(mode="json"),
                mediation_result=profile,
                llm_skipped=True,
                prompt_version=MEDIATION_PROMPT_VERSION,
                knowledge_condition=candidates.knowledge_condition,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
            )
        if model is None:
            profile = MediationProfile(
                state="insufficient",
                justification="LLM is not configured",
                unsupported=True,
                prompt_version=MEDIATION_PROMPT_VERSION,
            )
            return StrategyOutcome(
                primary=None,
                alternatives=_alternatives(candidates, None),
                routing_decision="review",
                decision_reason="llm_unavailable",
                mediation=profile.model_dump(mode="json"),
                mediation_result=profile,
                llm_skipped=True,
                prompt_version=MEDIATION_PROMPT_VERSION,
                knowledge_condition=candidates.knowledge_condition,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
                error="LLM is not configured",
            )

        prompt = build_mediation_prompt(cell, knowledge)
        try:
            result = await model.generate_json(
                prompt,
                ["mode"],
                prompt_version=MEDIATION_PROMPT_VERSION,
            )
        except LLMError as exc:
            profile = MediationProfile(
                state="insufficient",
                justification=str(exc),
                unsupported=True,
                model_id=model.model_id,
                prompt_version=MEDIATION_PROMPT_VERSION,
            )
            return StrategyOutcome(
                primary=None,
                alternatives=_alternatives(candidates, None),
                routing_decision="review",
                decision_reason="mediation_error",
                mediation=profile.model_dump(mode="json"),
                mediation_result=profile,
                llm_calls=list(exc.calls),
                prompt_version=MEDIATION_PROMPT_VERSION,
                knowledge_condition=candidates.knowledge_condition,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
                error=str(exc),
            )

        profile = parse_mediation_profile(
            result.data, knowledge, model_id=model.model_id
        )
        # A mediator that keeps the original value while a deterministic
        # candidate proposes a change is not "unchanged": prefer the
        # deterministic evidence rather than silently dropping the repair.
        observed_text = "" if cell.value is None else str(cell.value)
        if (
            profile.state == "aligned"
            and profile.repair == observed_text
            and cell.instruction is None
        ):
            deterministic = candidates.rule_candidate
            if deterministic is None and candidates.case_candidate is not None:
                deterministic = candidates.case_candidate.value
            if deterministic is not None and deterministic != observed_text:
                profile.repair = deterministic
                profile.justification = (
                    profile.justification
                    + " The mediator kept the original value, but deterministic "
                    "evidence proposes a different repair; that repair is used."
                ).strip()
        # A conflict must contain an actual conflict description. If the
        # mediator labels a cell conflicting without identifying any
        # disagreement, fall back to a deterministic candidate when one exists
        # rather than presenting an uninterpretable conflict.
        llm_calls = list(result.calls)
        needs_repair_retry = False
        if profile.state == "conflicting":
            cited_case_ids = set(profile.evidence_ids)
            cited_cases = [
                item.case
                for item in knowledge.cases
                if item.case.case_id in cited_case_ids
                or f"case:{item.case.case_id}" in cited_case_ids
            ]
            case_source_ids = set(
                candidates.case_candidate.source_ids
                if candidates.case_candidate is not None
                else []
            )
            observed_text = "" if cell.value is None else str(cell.value)
            relevant_case_values = {
                case.corrected_value
                for case in cited_cases
                if str(case.dirty_value).strip() == observed_text.strip()
                or case.case_id in case_source_ids
            }
            cited_rule_ids = {
                item.rule.rule_id
                for item in knowledge.rules
                if item.rule.rule_id in profile.evidence_ids
                or f"rule:{item.rule.rule_id}" in profile.evidence_ids
            }
            deterministic_conflict = bool(
                candidates.rule_candidate is not None
                and candidates.case_candidate is not None
                and candidates.rule_candidate
                != candidates.case_candidate.value
            )
            # A correction for a different dirty value is an example of the
            # convention, not evidence of a conflict for this cell.
            conflict_has_evidence = bool(
                len(relevant_case_values) > 1
                or (relevant_case_values and cited_rule_ids)
                or deterministic_conflict
            )
            if (
                not profile.disagreement
                and not profile.dkb_interpretation
                and not profile.cl_pattern
            ) or not conflict_has_evidence:
                fallback = candidates.rule_candidate
                if fallback is None and candidates.case_candidate is not None:
                    fallback = candidates.case_candidate.value
                if fallback is not None:
                    profile.state = "aligned"
                    profile.repair = fallback
                    profile.justification = (
                        profile.justification
                        + " The reported conflict was not supported by the retrieved evidence; "
                        "the deterministic evidence candidate is used."
                    ).strip()
                else:
                    profile.state = "insufficient"
                    profile.unsupported = True
                    needs_repair_retry = True
        if needs_repair_retry:
            retry_prompt = build_repair_retry_prompt(cell, knowledge)
            try:
                retry_result = await model.generate_json(
                    retry_prompt,
                    ["repair"],
                    prompt_version=MEDIATION_RETRY_PROMPT_VERSION,
                    max_tokens=400,
                )
                llm_calls.extend(retry_result.calls)
                retry_value = retry_result.data.get("repair")
                retry_text = None if retry_value is None else str(retry_value)
                if retry_text is not None and retry_text.strip() != "":
                    profile.state = "aligned"
                    profile.repair = retry_text
                    profile.unsupported = False
                    profile.evidence_ids = []
                    profile.justification = (
                        profile.justification
                        + " The reported conflict was not supported by a matching "
                        "correction; a focused repair retry returned the value above."
                    ).strip()
            except LLMError as exc:
                llm_calls.extend(list(exc.calls or []))
                profile.state = "insufficient"
                profile.unsupported = True
        if profile.state == "insufficient" and profile.repair is None:
            fallback = candidates.rule_candidate
            if fallback is None and candidates.case_candidate is not None:
                fallback = candidates.case_candidate.value
            if fallback is not None:
                profile.state = "aligned"
                profile.repair = fallback
                profile.unsupported = False
                profile.justification = (
                    profile.justification
                    + " The mediator returned no repair; the deterministic evidence candidate is used."
                ).strip()
        primary = profile.repair if profile.state != "conflicting" else None
        verification = None
        if primary is not None:
            verification = self.verifier.verify(
                cell,
                primary,
                knowledge,
                evidence_ids=profile.evidence_ids,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
            )

        if profile.state == "conflicting":
            routing = "review"
            reason = "mediation_conflicting"
        elif profile.state == "insufficient":
            routing = "review"
            reason = "mediation_insufficient_unsupported"
        elif primary is None:
            routing = "review"
            reason = "mediation_aligned_no_repair"
        else:
            unsafe = bool(
                verification
                and (
                    verification.violations
                    or verification.semantic_risk
                    in {"numeric_unverified", "conflict"}
                    or verification.scope_check == "fail"
                )
            )
            routing = "review" if unsafe else "suggest"
            reason = "mediation_aligned_reviewed" if unsafe else "mediation_aligned"

        return StrategyOutcome(
            primary=primary,
            alternatives=_alternatives(candidates, primary),
            routing_decision=routing,
            decision_reason=reason,
            verification=verification,
            mediation=profile.model_dump(mode="json"),
            mediation_result=profile,
            llm_calls=llm_calls,
            prompt_version=MEDIATION_PROMPT_VERSION,
            knowledge_condition=candidates.knowledge_condition,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
        )


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


class SequentialStrategy(BaseStrategy):
    """Rule-first orchestration with a certified fast path (paper Algorithm 2)."""

    name = "sequential"
    requires_llm = False
    description = (
        "Certified executable rules first; LLM fallback with rules and cases "
        "when the fast path is not certified."
    )

    async def process(
        self,
        cell: Cell,
        knowledge: RetrievedKnowledge,
        model: Optional[LLMAdapter],
    ) -> StrategyOutcome:
        candidates = compute_candidate_set(cell, knowledge)

        if (
            candidates.rule_execution.status == "applied"
            and candidates.rule_execution.value is not None
            and candidates.rule_execution.applied_rule_ids
        ):
            applied_ids = set(candidates.rule_execution.applied_rule_ids)
            contributing = [
                rule
                for rule in candidates.applicable_rules
                if rule.rule_id in applied_ids
            ]
            if contributing and all(rule_is_certified(rule) for rule in contributing):
                verification = self.verifier.verify(
                    cell,
                    candidates.rule_execution.value,
                    knowledge,
                    evidence_ids=list(candidates.rule_execution.applied_rule_ids),
                    rule_execution=candidates.rule_execution,
                    case_candidate=candidates.case_candidate,
                )
                if (
                    not verification.violations
                    and verification.rule_support == "demonstrated"
                    and verification.semantic_risk
                    not in {"numeric_unverified", "conflict"}
                ):
                    return StrategyOutcome(
                        primary=candidates.rule_execution.value,
                        alternatives=_alternatives(candidates, candidates.rule_execution.value),
                        routing_decision="suggest",
                        decision_reason="certified_rule_fast_path",
                        verification=verification,
                        llm_calls=[],
                        llm_skipped=True,
                        prompt_version="none",
                        knowledge_condition=candidates.knowledge_condition,
                        rule_execution=candidates.rule_execution,
                        case_candidate=candidates.case_candidate,
                    )

        alternatives = _alternatives(candidates, None)
        if model is None:
            return StrategyOutcome(
                primary=None,
                alternatives=alternatives,
                routing_decision="review",
                decision_reason="llm_unavailable",
                verification=None,
                llm_calls=[],
                llm_skipped=True,
                prompt_version=REPAIR_PROMPT_VERSION,
                knowledge_condition=candidates.knowledge_condition,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
                error="LLM is not configured; the uncertified fallback cannot run",
            )

        prompt = build_repair_prompt(cell, knowledge, candidates)
        try:
            result = await model.generate_json(
                prompt,
                ["repair"],
                prompt_version=REPAIR_PROMPT_VERSION,
            )
        except LLMError as exc:
            return StrategyOutcome(
                primary=None,
                alternatives=alternatives,
                routing_decision="review",
                decision_reason="llm_error",
                verification=None,
                llm_calls=list(exc.calls),
                prompt_version=REPAIR_PROMPT_VERSION,
                knowledge_condition=candidates.knowledge_condition,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
                error=str(exc),
            )

        primary = _normalise_primary(result.data)
        evidence = _evidence_ids(result.data)
        verification = self.verifier.verify(
            cell,
            primary,
            knowledge,
            evidence_ids=evidence,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
        )
        routing = (
            "review"
            if verification.violations
            or verification.semantic_risk in {"numeric_unverified", "conflict"}
            else "suggest"
        )
        return StrategyOutcome(
            primary=primary,
            alternatives=_alternatives(candidates, primary),
            routing_decision=routing,
            decision_reason=(
                "llm_fallback_reviewed"
                if routing == "review"
                else "llm_fallback"
            ),
            verification=verification,
            llm_calls=result.calls,
            prompt_version=REPAIR_PROMPT_VERSION,
            knowledge_condition=candidates.knowledge_condition,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
        )


class ParallelStrategy(BaseStrategy):
    """Legacy candidate-level mediation, kept for earlier experiments.

    This is not the historical conference baseline and is not registered for
    the UI. Use ``ConferenceParallelStrategy`` for the baseline and
    ``EvidenceParallelStrategy`` for the evidence-level control.
    """

    name = "candidate_parallel"
    requires_llm = True
    description = (
        "Legacy candidate-level mediation kept for earlier experiments; not "
        "the conference baseline."
    )

    async def process(
        self,
        cell: Cell,
        knowledge: RetrievedKnowledge,
        model: Optional[LLMAdapter],
    ) -> StrategyOutcome:
        candidates = compute_candidate_set(cell, knowledge)
        sources: Dict[str, Dict[str, Any]] = {}

        if candidates.rule_candidate is not None:
            rule_ids = list(candidates.rule_execution.applied_rule_ids)
            sources["DKB"] = {
                "value": candidates.rule_candidate,
                "score": _score_for(
                    knowledge, [f"rule:{rule_id}" for rule_id in rule_ids]
                ),
                "source": ", ".join(rule_ids) or "DKB",
            }
        if candidates.case_candidate is not None:
            case_ids = list(candidates.case_candidate.source_ids)
            sources["CL"] = {
                "value": candidates.case_candidate.value,
                "score": _score_for(
                    knowledge, [f"case:{case_id}" for case_id in case_ids]
                ),
                "source": ", ".join(case_ids) or "CL",
            }

        base = dict(
            prompt_version=CONFERENCE_MEDIATION_PROMPT_VERSION,
            knowledge_condition=candidates.knowledge_condition,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
        )

        if not sources:
            return StrategyOutcome(
                primary=None,
                alternatives=[],
                routing_decision="review",
                decision_reason="no_evidence",
                llm_calls=[],
                llm_skipped=True,
                **base,
            )

        if len(sources) == 1:
            source = next(iter(sources.values()))
            return StrategyOutcome(
                primary=source["value"],
                alternatives=[],
                routing_decision="suggest",
                decision_reason="single_source",
                llm_calls=[],
                llm_skipped=True,
                **base,
            )

        if model is None:
            raise LLMConfigurationError("parallel strategy requires a configured LLM")

        prompt = _mediation_prompt(cell, sources)
        try:
            result = await model.generate_json(
                prompt,
                ["mode", "decision"],
                prompt_version=CONFERENCE_MEDIATION_PROMPT_VERSION,
            )
        except LLMError as exc:
            values = [source["value"] for source in sources.values()]
            aligned = len(set(values)) == 1
            scores = [source["score"] for source in sources.values()]
            score_diff = max(scores) - min(scores) if scores else 0.0
            severity = (
                "none"
                if aligned
                else "high"
                if score_diff > 0.5
                else "medium"
                if score_diff > 0.2
                else "low"
            )
            mediation = {
                "mode": "aligned" if aligned else "conflict",
                "decision": values[0] if aligned else None,
                "reasoning": "Fallback simple analysis",
                "confidence": 0.5,
                "severity": severity,
                "sources": sources,
            }
            return StrategyOutcome(
                primary=values[0] if aligned else None,
                alternatives=_alternatives(candidates, values[0] if aligned else None),
                routing_decision="suggest" if aligned else "review",
                decision_reason=(
                    "llm_error_fallback_aligned"
                    if aligned
                    else "llm_error_fallback_conflict"
                ),
                mediation=mediation,
                llm_calls=list(exc.calls),
                error=str(exc),
                **base,
            )

        mode = str(result.data.get("mode", "")).strip().lower()
        decision = result.data.get("decision")
        if mode == "aligned":
            primary = None if decision is None else str(decision)
            if primary is None:
                primary = max(
                    sources.values(), key=lambda source: source["score"]
                )["value"]
            mediation = {
                "mode": "aligned",
                "decision": primary,
                "reasoning": result.data.get("reasoning", ""),
                "confidence": result.data.get("confidence"),
                "severity": "none",
                "sources": sources,
            }
            return StrategyOutcome(
                primary=primary,
                alternatives=_alternatives(candidates, primary),
                routing_decision="suggest",
                decision_reason="mediated_aligned",
                mediation=mediation,
                llm_calls=result.calls,
                **base,
            )
        if mode == "conflict":
            scores = [source["score"] for source in sources.values()]
            score_diff = max(scores) - min(scores) if scores else 0.0
            severity = (
                "high" if score_diff > 0.5 else "medium" if score_diff > 0.2 else "low"
            )
            mediation = {
                "mode": "conflict",
                "decision": decision,
                "reasoning": result.data.get("reasoning", ""),
                "confidence": result.data.get("confidence"),
                "severity": severity,
                "sources": sources,
            }
            primary = None
            return StrategyOutcome(
                primary=primary,
                alternatives=_alternatives(candidates, primary),
                routing_decision="review",
                decision_reason=(
                    str(decision)
                    if decision
                    else "mediated_conflict_conflict_summary"
                ),
                mediation=mediation,
                llm_calls=result.calls,
                **base,
            )
        mediation = {
            "mode": mode,
            "decision": decision,
            "reasoning": result.data.get("reasoning", ""),
            "confidence": result.data.get("confidence"),
            "sources": sources,
        }
        return StrategyOutcome(
            primary=None,
            alternatives=_alternatives(candidates, None),
            routing_decision="review",
            decision_reason="invalid_mediation_mode",
            mediation=mediation,
            llm_calls=result.calls,
            error=f"unexpected mediation mode: {mode!r}",
            **base,
        )


class ConferenceParallelStrategy(BaseStrategy):
    """Historical conference baseline, reconstructed from the original flow.

    It calls the repair LLM with the retrieved evidence context, then computes
    mediation metadata from the retrieved DKB/CL evidence.  The mediation
    disagreement is recorded but does not change the historical routing: the
    repair is suggested when the model returned one.  This is deliberately not
    the same as the new evidence-level parallel control.
    """

    name = "parallel"
    requires_llm = True
    description = (
        "Historical conference baseline: retrieved DKB/CL context feeds one "
        "repair call, followed by mediation metadata; routing preserves the "
        "original suggest behavior."
    )

    async def process(
        self,
        cell: Cell,
        knowledge: RetrievedKnowledge,
        model: Optional[LLMAdapter],
    ) -> StrategyOutcome:
        if model is None:
            raise LLMConfigurationError("conference parallel requires a configured LLM")

        candidates = compute_candidate_set(cell, knowledge)
        prompt = build_conference_repair_prompt(cell, knowledge)
        calls: List[LLMResponse] = []
        error: Optional[str] = None
        try:
            result = await model.generate_json(
                prompt,
                ["value"],
                prompt_version=CONFERENCE_HISTORICAL_PROMPT_VERSION,
            )
        except LLMError as exc:
            return StrategyOutcome(
                primary=None,
                routing_decision="review",
                decision_reason="conference_llm_error",
                llm_calls=list(exc.calls),
                prompt_version=CONFERENCE_HISTORICAL_PROMPT_VERSION,
                knowledge_condition=candidates.knowledge_condition,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
                error=str(exc),
            )

        calls.extend(result.calls)
        raw = result.data.get("value")
        primary = None
        if raw is not None:
            primary = raw if isinstance(raw, str) else str(raw)
            primary = primary if primary != "" else None

        sources: Dict[str, Dict[str, Any]] = {}
        if knowledge.rules:
            top = knowledge.rules[0]
            sources["DKB"] = {
                "value": top.text,
                "score": top.score,
                "source": top.rule.rule_id,
            }
        if knowledge.cases:
            top = knowledge.cases[0]
            sources["CL"] = {
                "value": top.text,
                "score": top.score,
                "source": top.case.case_id,
            }

        mediation: Optional[Dict[str, Any]] = None
        if len(sources) > 1:
            mediation_prompt = _mediation_prompt(cell, sources)
            try:
                mediation_result = await model.generate_json(
                    mediation_prompt,
                    ["mode", "decision"],
                    prompt_version=CONFERENCE_MEDIATION_PROMPT_VERSION,
                )
                calls.extend(mediation_result.calls)
                mode = str(mediation_result.data.get("mode", "")).strip().lower()
                if mode not in {"aligned", "conflict"}:
                    mode = "conflict"
                mediation = {
                    "mode": mode,
                    "decision": mediation_result.data.get("decision"),
                    "reasoning": mediation_result.data.get("reasoning", ""),
                    "confidence": mediation_result.data.get("confidence"),
                    "severity": _mediation_severity(sources, mode),
                    "sources": sources,
                    "historical": True,
                }
            except LLMError as exc:
                calls.extend(exc.calls)
                mediation = _fallback_mediation(sources)
                mediation["historical"] = True
                error = str(exc)
        elif sources:
            only = next(iter(sources.values()))
            mediation = {
                "mode": "aligned",
                "decision": only["value"],
                "reasoning": "Single source, no conflict",
                "confidence": 0.5,
                "severity": "none",
                "sources": sources,
                "historical": True,
            }

        routing = "suggest" if primary is not None else "review"
        reason = "conference_repair"
        if mediation is not None:
            reason += f"_{mediation['mode']}_metadata"
        if primary is None:
            reason = "conference_no_repair"

        return StrategyOutcome(
            primary=primary,
            alternatives=[],
            routing_decision=routing,
            decision_reason=reason,
            verification=None,
            mediation=mediation,
            llm_calls=calls,
            prompt_version=CONFERENCE_HISTORICAL_PROMPT_VERSION,
            knowledge_condition=candidates.knowledge_condition,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
            error=error,
        )


class EvidenceParallelStrategy(BaseStrategy):
    """New evidence-level parallel control, not the conference baseline.

    Both DKB and CL evidence are supplied to one repair prompt even when the
    sources contain only textual rules or non-adaptable cases.  This separates
    "the evidence was available" from "a deterministic candidate exists".
    """

    name = "evidence_parallel"
    requires_llm = True
    description = (
        "New evidence-level parallel control: DKB and CL evidence are shown to "
        "one repair LLM even without executable candidates; conflict summaries "
        "route to review. Not the historical conference baseline."
    )

    async def process(
        self,
        cell: Cell,
        knowledge: RetrievedKnowledge,
        model: Optional[LLMAdapter],
    ) -> StrategyOutcome:
        if model is None:
            raise LLMConfigurationError("evidence parallel requires a configured LLM")

        candidates = compute_candidate_set(cell, knowledge)
        prompt = build_evidence_parallel_prompt(cell, knowledge, candidates)
        try:
            result = await model.generate_json(
                prompt,
                ["repair"],
                prompt_version=EVIDENCE_PARALLEL_PROMPT_VERSION,
            )
        except LLMError as exc:
            return StrategyOutcome(
                primary=None,
                routing_decision="review",
                decision_reason="evidence_parallel_llm_error",
                llm_calls=list(exc.calls),
                prompt_version=EVIDENCE_PARALLEL_PROMPT_VERSION,
                knowledge_condition=candidates.knowledge_condition,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
                error=str(exc),
            )

        primary = _normalise_primary(result.data)
        conflict_summary = result.data.get("conflict_summary")
        mediation = (
            {"conflict_summary": str(conflict_summary)}
            if conflict_summary
            else None
        )
        routing = "suggest" if primary is not None and not conflict_summary else "review"
        if primary is None:
            reason = "evidence_parallel_no_repair"
        elif conflict_summary:
            reason = "evidence_parallel_conflict"
        else:
            reason = "evidence_parallel_aligned"

        return StrategyOutcome(
            primary=primary,
            alternatives=_alternatives(candidates, primary),
            routing_decision=routing,
            decision_reason=reason,
            verification=None,
            mediation=mediation,
            llm_calls=result.calls,
            prompt_version=EVIDENCE_PARALLEL_PROMPT_VERSION,
            knowledge_condition=candidates.knowledge_condition,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
        )


class RoleAwareStrategy(BaseStrategy):
    """Cases propose and scoped rules verify (paper Algorithm 3)."""

    name = "role_aware"
    requires_llm = True
    description = (
        "Main journal method: evidence-conditioned proposal, deterministic "
        "verification, one repair retry, and conservative review routing."
    )

    async def process(
        self,
        cell: Cell,
        knowledge: RetrievedKnowledge,
        model: Optional[LLMAdapter],
    ) -> StrategyOutcome:
        if model is None:
            raise LLMConfigurationError("role_aware strategy requires a configured LLM")

        candidates = compute_candidate_set(cell, knowledge)
        prompt = build_repair_prompt(cell, knowledge, candidates)
        try:
            result = await model.generate_json(
                prompt,
                ["repair"],
                prompt_version=REPAIR_PROMPT_VERSION,
            )
        except LLMError as exc:
            return StrategyOutcome(
                primary=None,
                alternatives=_alternatives(candidates, None),
                routing_decision="review",
                decision_reason="llm_error",
                verification=None,
                llm_calls=list(exc.calls),
                prompt_version=REPAIR_PROMPT_VERSION,
                knowledge_condition=candidates.knowledge_condition,
                rule_execution=candidates.rule_execution,
                case_candidate=candidates.case_candidate,
                error=str(exc),
            )

        primary = _normalise_primary(result.data)
        evidence = _evidence_ids(result.data)
        calls: List[LLMResponse] = list(result.calls)
        verification = self.verifier.verify(
            cell,
            primary,
            knowledge,
            evidence_ids=evidence,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
        )
        error: Optional[str] = None

        if verification.violations:
            retry_prompt = build_repair_prompt(
                cell,
                knowledge,
                candidates,
                violations=verification.violations,
                previous_candidate=primary,
            )
            try:
                retry_result = await model.generate_json(
                    retry_prompt,
                    ["repair"],
                    prompt_version=REPAIR_PROMPT_VERSION,
                )
                calls.extend(retry_result.calls)
                primary = _normalise_primary(retry_result.data)
                evidence = _evidence_ids(retry_result.data)
                verification = self.verifier.verify(
                    cell,
                    primary,
                    knowledge,
                    evidence_ids=evidence,
                    rule_execution=candidates.rule_execution,
                    case_candidate=candidates.case_candidate,
                )
            except LLMError as exc:
                calls.extend(exc.calls)
                error = str(exc)

        suggested = (
            not verification.violations
            and (
                verification.rule_support == "demonstrated"
                or verification.case_support == "demonstrated"
            )
            and verification.scope_check != "fail"
            and verification.semantic_risk
            not in {"numeric_unverified", "conflict"}
        )
        if suggested:
            if (
                verification.rule_support == "demonstrated"
                and verification.case_support == "demonstrated"
            ):
                reason = "verified_rule_and_case_support"
            elif verification.rule_support == "demonstrated":
                reason = "verified_rule_support"
            else:
                reason = "verified_case_support"
        elif verification.review_reasons:
            reason = "; ".join(verification.review_reasons)
        else:
            reason = "verification_incomplete"

        return StrategyOutcome(
            primary=primary,
            alternatives=_alternatives(candidates, primary),
            routing_decision="suggest" if suggested else "review",
            decision_reason=reason,
            verification=verification,
            llm_calls=calls,
            prompt_version=REPAIR_PROMPT_VERSION,
            knowledge_condition=candidates.knowledge_condition,
            rule_execution=candidates.rule_execution,
            case_candidate=candidates.case_candidate,
            error=error,
        )


STRATEGIES: Dict[str, BaseStrategy] = {
    "mediation": MediationStrategy(),
    "sequential": SequentialStrategy(),
    "parallel": ConferenceParallelStrategy(),
    "evidence_parallel": EvidenceParallelStrategy(),
    "role_aware": RoleAwareStrategy(),
}


def get_strategy(name: str) -> BaseStrategy:
    try:
        return STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown strategy: {name!r}; expected one of {sorted(STRATEGIES)}"
        ) from exc


def list_strategies() -> List[StrategyInfo]:
    return [
        StrategyInfo(
            name=name,
            requires_llm=strategy.requires_llm,
            is_default=name == DEFAULT_STRATEGY,
            description=strategy.description,
        )
        for name, strategy in STRATEGIES.items()
    ]


__all__ = [
    "CandidateSet",
    "CONFERENCE_MEDIATION_PROMPT_VERSION",
    "DEFAULT_STRATEGY",
    "MEDIATION_PROMPT_VERSION",
    "REPAIR_PROMPT_VERSION",
    "STRATEGIES",
    "MediationStrategy",
    "build_mediation_prompt",
    "build_repair_prompt",
    "compute_candidate_set",
    "get_strategy",
    "list_strategies",
    "parse_mediation_profile",
]
