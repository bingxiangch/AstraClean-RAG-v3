"""Knowledge loading and separate DKB/CL retrieval.

The loader accepts both the legacy JSONL files used by the conference
prototype (``id`` / ``table`` / ``domain_rule`` and
``id`` / ``table`` / ``dirty_value`` / ``clean_value``) and the extended
journal schema.  Retrieval keeps the two sources separate and records stable
identifiers, scores and the filters that produced them.

Embedding scoring is optional.  When no embedder is supplied the retriever uses
a deterministic lexical similarity; this keeps unit tests and offline demos
reproducible.  ``make_sentence_transformer_embedder`` provides the same
``all-MiniLM-L6-v2`` model used by the conference prototype.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from pydantic import Field

from .models import (
    Case,
    Cell,
    ResearchModel,
    RetrievedCase,
    RetrievedKnowledge,
    RetrievedRule,
    RetrievalTrace,
    Rule,
    utc_now,
)
from .rule_engine import (
    context_matches,
    context_relation,
    normalise_column,
    normalise_context_value,
    normalise_dataset,
)

Embedder = Callable[[str], Sequence[float]]

_DATASET_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def canonical_dataset(value: str) -> str:
    text = str(value).strip()
    return "beers" if text.casefold() in {"beer", "beers"} else text


def dataset_file_stem(value: str) -> str:
    canonical = canonical_dataset(value)
    return "beer" if canonical.casefold() == "beers" else canonical


class KnowledgeError(ValueError):
    """Raised when knowledge cannot be loaded or is outside the allowed root."""


class KnowledgeBase(ResearchModel):
    rules: List[Rule] = Field(default_factory=list)
    cases: List[Case] = Field(default_factory=list)
    source_files: Dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Loading and legacy compatibility
# ---------------------------------------------------------------------------


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if value:
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            pass
    return utc_now()


def parse_rows(
    text: str, suffix: str, source: str = "<memory>"
) -> List[Dict[str, Any]]:
    """Parse a ``.jsonl`` or ``.json`` knowledge document."""

    suffix = suffix.lower()
    if suffix == ".jsonl":
        rows: List[Dict[str, Any]] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise KnowledgeError(
                    f"{source}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                raise KnowledgeError(
                    f"{source}:{line_number}: expected a JSON object"
                )
            rows.append(row)
        return rows
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise KnowledgeError(f"{source}: invalid JSON: {exc.msg}") from exc
        if isinstance(data, list):
            if not all(isinstance(item, dict) for item in data):
                raise KnowledgeError(
                    f"{source}: expected an array of JSON objects"
                )
            return data
        if isinstance(data, dict):
            for key in ("rules", "cases", "items", "data"):
                value = data.get(key)
                if isinstance(value, list):
                    return value
            return [data]
        raise KnowledgeError(f"{source}: unsupported JSON structure")
    raise KnowledgeError(f"unsupported knowledge file type: {suffix}")


def load_rows(path: Path) -> List[Dict[str, Any]]:
    """Load a ``.jsonl`` or ``.json`` array of objects from disk."""

    if not path.exists():
        raise KnowledgeError(f"knowledge file does not exist: {path}")
    return parse_rows(path.read_text(encoding="utf-8"), path.suffix, str(path))


def rule_from_row(row: Dict[str, Any]) -> Rule:
    """Convert a legacy or extended rule row into a ``Rule``."""

    if not isinstance(row, dict):
        raise KnowledgeError("rule rows must be JSON objects")
    data = dict(row)
    legacy = "rule_id" not in data

    if "rule_id" not in data:
        if "id" not in data:
            raise KnowledgeError("rule is missing rule_id (or legacy id)")
        data["rule_id"] = str(data.pop("id"))
    else:
        data["rule_id"] = str(data["rule_id"])

    column = (
        data.get("column")
        or data.get("column_name")
        or data.get("attr")
        or data.get("attribute")
    )
    if not column:
        raise KnowledgeError(f"rule {data['rule_id']} is missing a column")
    data["column"] = str(column)
    data.pop("column_name", None)
    data.pop("attr", None)
    data.pop("attribute", None)

    if "dataset_scope" not in data:
        for key in ("table", "dataset"):
            if key in data:
                data["dataset_scope"] = data.pop(key)
                break
    if "description" not in data:
        for key in ("domain_rule", "rule", "text"):
            if key in data:
                data["description"] = data.pop(key)
                break
    data.setdefault("description", "")
    data.pop("rule", None)

    if "origin" not in data:
        data["origin"] = "clean_sample" if legacy else "manual"
    if "created_at" not in data and "timestamp" in data:
        data["created_at"] = _parse_datetime(data.get("timestamp"))
    data.pop("timestamp", None)

    has_executable = bool(data.get("transformation") or data.get("output_constraints"))
    if "rule_type" not in data:
        data["rule_type"] = "executable" if has_executable else "textual"
    data.setdefault("status", "active")

    if legacy:
        metadata = dict(data.get("metadata") or {})
        metadata.setdefault("legacy_conference_row", True)
        data["metadata"] = metadata

    try:
        return Rule(**data)
    except Exception as exc:
        raise KnowledgeError(f"invalid rule {data.get('rule_id')}: {exc}") from exc


def _stable_case_id(row: Dict[str, Any]) -> str:
    payload = "|".join(
        str(row.get(key, ""))
        for key in ("column", "dirty_value", "clean_value", "corrected_value", "timestamp")
    )
    return "case-" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def case_from_row(row: Dict[str, Any]) -> Case:
    """Convert a legacy or extended correction row into a ``Case``.

    The correction log is, by definition, a log of validated decisions.  The
    system never writes an automatically generated LLM answer into the CL; this
    loader therefore records the declared validation source (default ``human``)
    and marks legacy rows so that analyses can distinguish them.
    """

    if not isinstance(row, dict):
        raise KnowledgeError("case rows must be JSON objects")
    data = dict(row)
    legacy = "case_id" not in data
    source_cell_id = data.get("cell_id")

    if "case_id" not in data:
        if "id" in data:
            data["case_id"] = str(data["id"])
        elif source_cell_id is not None:
            data["case_id"] = str(source_cell_id)
        else:
            data["case_id"] = _stable_case_id(data)
    else:
        data["case_id"] = str(data["case_id"])
    data.pop("id", None)

    column = (
        data.get("column")
        or data.get("column_name")
        or data.get("attr")
        or data.get("attribute")
    )
    if not column:
        raise KnowledgeError(f"case {data['case_id']} is missing a column")
    data["column"] = str(column)
    data.pop("column_name", None)
    data.pop("attr", None)
    data.pop("attribute", None)

    if "dirty_value" not in data and "dirty" in data:
        data["dirty_value"] = data.pop("dirty")
    if "dirty_value" not in data:
        raise KnowledgeError(f"case {data['case_id']} is missing dirty_value")
    if data.get("dirty_value") is None:
        raise KnowledgeError(f"case {data['case_id']} has a null dirty_value")
    corrected = data.get("corrected_value")
    if corrected is None:
        corrected = data.get("clean_value")
    if corrected is None:
        corrected = data.get("clean")
    if corrected is None:
        raise KnowledgeError(f"case {data['case_id']} is missing corrected_value")
    data["dirty_value"] = str(data["dirty_value"])
    data["corrected_value"] = str(corrected)
    data.pop("clean_value", None)
    data.pop("clean", None)

    if "row_context" not in data:
        for key in ("context", "row"):
            if key in data:
                data["row_context"] = data.pop(key)
                break
    if data.get("row_context") is None:
        data["row_context"] = {}

    if "dataset_scope" not in data:
        for key in ("table", "dataset"):
            if key in data:
                data["dataset_scope"] = data.pop(key)
                break

    if "created_at" not in data and "timestamp" in data:
        data["created_at"] = _parse_datetime(data.get("timestamp"))
    data.pop("timestamp", None)
    data.setdefault("validation_source", "human")
    data.setdefault("reviewer_decision", "accepted")
    data.setdefault("status", "active")

    metadata = dict(data.pop("metadata", {}) or {})
    if source_cell_id is not None:
        metadata.setdefault("cell_id", str(source_cell_id))
    data.pop("cell_id", None)
    for key in ("row", "partition"):
        if key in data:
            metadata.setdefault(key, data.pop(key))
    if legacy:
        metadata.setdefault("legacy_conference_row", True)
    if metadata:
        data["metadata"] = metadata

    try:
        return Case(**data)
    except Exception as exc:
        raise KnowledgeError(f"invalid case {data.get('case_id')}: {exc}") from exc


def validate_unique_ids(knowledge: KnowledgeBase) -> KnowledgeBase:
    """Reject duplicate rule/case identifiers.

    Stable unique IDs are required for evidence provenance and for the
    promotion workflow in Phase 2.
    """

    rule_ids = set()
    for rule in knowledge.rules:
        if rule.rule_id in rule_ids:
            raise KnowledgeError(f"duplicate rule_id: {rule.rule_id}")
        rule_ids.add(rule.rule_id)
    case_ids = set()
    for case in knowledge.cases:
        if case.case_id in case_ids:
            raise KnowledgeError(f"duplicate case_id: {case.case_id}")
        case_ids.add(case.case_id)
    return knowledge


def build_inline_knowledge(
    rules: Optional[Iterable[Dict[str, Any]]] = None,
    cases: Optional[Iterable[Dict[str, Any]]] = None,
) -> KnowledgeBase:
    return validate_unique_ids(
        KnowledgeBase(
            rules=[rule_from_row(row) for row in (rules or [])],
            cases=[case_from_row(row) for row in (cases or [])],
        )
    )


class KnowledgeRepository:
    """File-backed repository restricted to a configured knowledge root."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    def _resolve(self, path: Path | str) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        root = self.root.resolve()
        if not resolved.is_relative_to(root):
            raise KnowledgeError(
                "knowledge path escapes the configured knowledge directory"
            )
        return resolved

    @staticmethod
    def _dataset_name(dataset: str) -> str:
        if not dataset or not _DATASET_RE.fullmatch(dataset):
            raise KnowledgeError(f"invalid dataset name: {dataset!r}")
        return canonical_dataset(dataset)

    def _resolve_dataset_file(self, filenames: List[str]) -> Path:
        """Pick the first existing file, falling back to the canonical name."""

        resolved = [self._resolve(name) for name in filenames]
        for candidate in resolved:
            if candidate.exists():
                return candidate
        return resolved[0]

    def load_rules(
        self, dataset: Optional[str] = None, path: Optional[str | Path] = None
    ) -> tuple[List[Rule], Optional[Path]]:
        if path is not None:
            resolved = self._resolve(path)
        elif dataset is not None:
            self._dataset_name(dataset)
            stem = dataset_file_stem(dataset)
            resolved = self._resolve_dataset_file(
                [
                    f"domain_kb_{stem}.jsonl",
                    f"domain_kb_{stem}.json",
                    f"kb_{stem}.json",
                    f"kb_{stem}.jsonl",
                ],
            )
        else:
            return [], None
        rows = load_rows(resolved)
        rules = [rule_from_row(row) for row in rows]
        if dataset is not None:
            scope = canonical_dataset(dataset)
            for rule in rules:
                if rule.dataset_scope is None:
                    rule.dataset_scope = scope
        return rules, resolved

    def load_cases(
        self, dataset: Optional[str] = None, path: Optional[str | Path] = None
    ) -> tuple[List[Case], Optional[Path]]:
        if path is not None:
            resolved = self._resolve(path)
        elif dataset is not None:
            self._dataset_name(dataset)
            stem = dataset_file_stem(dataset)
            resolved = self._resolve_dataset_file(
                [
                    f"history_log_{stem}.jsonl",
                    f"history_log_{stem}.json",
                    f"cl_{stem}.json",
                    f"cl_{stem}.jsonl",
                ],
            )
        else:
            return [], None
        rows = load_rows(resolved)
        cases = [case_from_row(row) for row in rows]
        if dataset is not None:
            scope = canonical_dataset(dataset)
            for case in cases:
                if case.dataset_scope is None:
                    case.dataset_scope = scope
        return cases, resolved

    def load(
        self,
        dataset: Optional[str] = None,
        rules_path: Optional[str | Path] = None,
        cases_path: Optional[str | Path] = None,
    ) -> KnowledgeBase:
        if not dataset and not rules_path and not cases_path:
            raise KnowledgeError("no knowledge dataset or file path was provided")
        rules, rules_file = self.load_rules(dataset, rules_path)
        cases, cases_file = self.load_cases(dataset, cases_path)
        source_files = {
            key: str(path)
            for key, path in (("rules", rules_file), ("cases", cases_file))
            if path is not None
        }
        return validate_unique_ids(
            KnowledgeBase(rules=rules, cases=cases, source_files=source_files)
        )


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def build_query_text(cell: Cell) -> str:
    value = "" if cell.value is None else str(cell.value)
    context = json.dumps(cell.context or {}, sort_keys=True, ensure_ascii=False)
    return f"column: {cell.column} | dirty value: {value} | row context: {context}"


def build_rule_text(rule: Rule) -> str:
    description = rule.description or (
        f"{rule.transformation.kind}: "
        f"{json.dumps(rule.transformation.params, sort_keys=True, ensure_ascii=False)}"
        if rule.transformation
        else ""
    )
    return f"column: {rule.column} | rule: {description}"


def build_case_text(case: Case) -> str:
    return (
        f"Repair log | dataset: {case.dataset_scope or ''} | column: {case.column} "
        f"| change '{case.dirty_value}' -> '{case.corrected_value}'"
    )


def _lexical_similarity(query: str, document: str) -> float:
    query_tokens = set(re.findall(r"[a-z0-9]+", query.casefold()))
    document_tokens = set(re.findall(r"[a-z0-9]+", document.casefold()))
    if not query_tokens or not document_tokens:
        return 0.0
    return len(query_tokens & document_tokens) / len(query_tokens | document_tokens)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class KnowledgeRetriever:
    """Separate, column-aware DKB and CL retrieval with provenance trace."""

    def __init__(self, embed_fn: Optional[Embedder] = None):
        self.embed_fn = embed_fn
        self._embedding_cache: Dict[str, List[float]] = {}

    def _embed(self, text: str) -> List[float]:
        if text in self._embedding_cache:
            return self._embedding_cache[text]
        vector = list(self.embed_fn(text))  # type: ignore[misc]
        vector = [float(value) for value in vector]
        self._embedding_cache[text] = vector
        return vector

    def _scores(
        self, query: str, documents: List[tuple[str, str]]
    ) -> tuple[Dict[str, float], str]:
        """Return scores keyed by stable id and the scoring mode used."""

        if self.embed_fn is not None:
            try:
                query_vector = self._embed(query)
                return (
                    {
                        stable_id: _cosine(query_vector, self._embed(text))
                        for stable_id, text in documents
                    },
                    "embedding",
                )
            except Exception:
                # A broken embedder must not turn into silently invented
                # semantic scores; fall back transparently and record it.
                return (
                    {
                        stable_id: _lexical_similarity(query, text)
                        for stable_id, text in documents
                    },
                    "lexical_fallback",
                )
        return (
            {
                stable_id: _lexical_similarity(query, text)
                for stable_id, text in documents
            },
            "lexical",
        )

    @staticmethod
    def _scope_ok(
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

    def retrieve(
        self,
        knowledge: KnowledgeBase,
        cell: Cell,
        *,
        top_k_rules: int = 3,
        top_k_cases: int = 3,
    ) -> RetrievedKnowledge:
        query = build_query_text(cell)
        excluded: Dict[str, int] = {}

        def exclude(key: str) -> None:
            excluded[key] = excluded.get(key, 0) + 1

        eligible_rules: List[Rule] = []
        for rule in knowledge.rules:
            if rule.status != "active":
                exclude("rules_inactive")
                continue
            if normalise_column(rule.column) != normalise_column(cell.column):
                exclude("rules_other_column")
                continue
            if not self._scope_ok(
                rule.dataset_scope,
                cell.dataset,
                rule.policy_version,
                cell.policy_version,
            ):
                if rule.dataset_scope and normalise_dataset(rule.dataset_scope) != normalise_dataset(cell.dataset):
                    exclude("rules_other_dataset")
                else:
                    exclude("rules_other_policy")
                continue
            if not context_matches(rule.context_scope, cell.context):
                exclude("rules_out_of_context")
                continue
            eligible_rules.append(rule)

        eligible_cases: List[tuple[Case, str]] = []
        for case in knowledge.cases:
            if case.status != "active":
                exclude("cases_inactive")
                continue
            if normalise_column(case.column) != normalise_column(cell.column):
                exclude("cases_other_column")
                continue
            if not self._scope_ok(
                case.dataset_scope,
                cell.dataset,
                case.policy_version,
                cell.policy_version,
            ):
                if case.dataset_scope and normalise_dataset(case.dataset_scope) != normalise_dataset(cell.dataset):
                    exclude("cases_other_dataset")
                else:
                    exclude("cases_other_policy")
                continue
            relation = context_relation(case.row_context, cell.context)
            eligible_cases.append((case, relation))

        rule_documents = [
            (f"rule:{rule.rule_id}", build_rule_text(rule)) for rule in eligible_rules
        ]
        case_documents = [
            (f"case:{case.case_id}", build_case_text(case))
            for case, _relation in eligible_cases
        ]
        rule_scores, rule_mode = self._scores(query, rule_documents)
        case_scores, case_mode = self._scores(query, case_documents)

        scored_rules = sorted(
            ((rule_scores[f"rule:{rule.rule_id}"], rule) for rule in eligible_rules),
            key=lambda item: (-item[0], item[1].rule_id),
        )
        scored_cases = sorted(
            ((case_scores[f"case:{case.case_id}"], case, relation)
             for case, relation in eligible_cases),
            key=lambda item: (-item[0], item[1].case_id),
        )

        selected_rules = scored_rules[: max(0, top_k_rules)]
        selected_cases = scored_cases[: max(0, top_k_cases)]

        retrieved_rules = [
            RetrievedRule(
                rule=rule,
                score=round(score, 6),
                text=build_rule_text(rule),
            )
            for score, rule in selected_rules
        ]
        retrieved_cases = [
            RetrievedCase(
                case=case,
                score=round(score, 6),
                text=build_case_text(case),
                context_status=relation,  # type: ignore[arg-type]
            )
            for score, case, relation in selected_cases
        ]

        scores: Dict[str, float] = {}
        scores.update(
            {f"rule:{rule.rule_id}": round(score, 6) for score, rule in scored_rules}
        )
        scores.update(
            {f"case:{case.case_id}": round(score, 6) for score, case, _ in scored_cases}
        )

        trace = RetrievalTrace(
            filters={
                "column": cell.column,
                "dataset": cell.dataset,
                "policy_version": cell.policy_version,
                "active_only": True,
                "covered_cases_excluded": False,
                "scoring": rule_mode if rule_mode == case_mode else f"{rule_mode}/{case_mode}",
                "out_of_context_cases": sum(
                    1 for _case, relation in eligible_cases if relation == "out_of_context"
                ),
                "context_unknown_cases": sum(
                    1 for _case, relation in eligible_cases if relation == "unknown"
                ),
                "top_k_rules": top_k_rules,
                "top_k_cases": top_k_cases,
            },
            rule_ids=[item.rule.rule_id for item in retrieved_rules],
            case_ids=[item.case.case_id for item in retrieved_cases],
            scores=scores,
            out_of_context_case_ids=[
                item.case.case_id
                for item in retrieved_cases
                if item.context_status == "out_of_context"
            ],
            excluded=excluded,
        )
        return RetrievedKnowledge(
            rules=retrieved_rules, cases=retrieved_cases, trace=trace
        )


def make_sentence_transformer_embedder(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Embedder:
    """Lazily build the same embedding model used by the conference prototype."""

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(text: str) -> List[float]:
        return model.encode(text).tolist()

    return embed
