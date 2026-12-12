"""Build DKB rules, CL seed cases and target-policy text from training rows.

Only cells/rows assigned to the training split are used.  Seed CL entries are
explicitly labelled ``oracle_simulation`` because they are derived from the
benchmark's reference values, not from a real reviewer.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import Field

from ..models import Case, ResearchModel, Rule, TransformSpec
from ..rule_engine import (
    apply_transformation,
    execute_rules,
    normalise_column,
    parse_single_number,
    rule_applies,
)
from .datasets import BenchmarkCell, BenchmarkDataset, NULL_TOKENS
from .splits import SplitManifest, row_indices_for_split


class KnowledgePools(ResearchModel):
    dataset: str
    rules: List[Rule] = Field(default_factory=list)
    acquired_rules: List[Rule] = Field(default_factory=list)
    cases: List[Case] = Field(default_factory=list)
    policy_text_by_column: Dict[str, str] = Field(default_factory=dict)
    train_row_indices: List[int] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)


def _is_null_token(value: str) -> bool:
    return str(value).strip().casefold() in NULL_TOKENS


def _case_mode(values: Sequence[str]) -> Tuple[Optional[str], float]:
    if not values:
        return None, 0.0
    counts = Counter()
    for value in values:
        if value.isupper():
            counts["upper"] += 1
        elif value.islower():
            counts["lower"] += 1
        elif value.istitle():
            counts["title"] += 1
    if not counts:
        return None, 0.0
    mode, count = counts.most_common(1)[0]
    return mode, count / len(values)


def _decimals(value: str) -> Optional[int]:
    if "." not in value:
        return None
    fraction = value.split(".", 1)[1]
    return len(fraction) if fraction.isdigit() else None


def _slug(column: str) -> str:
    return normalise_column(column)[:24] or "column"


def _rule_id(dataset: str, column: str, kind: str, index: int = 0) -> str:
    return f"dkb-{dataset}-{_slug(column)}-{kind}-{index}"


def _policy_text(column: str, values: Sequence[str]) -> str:
    non_empty = [value for value in values if value.strip() and not _is_null_token(value)]
    if not non_empty:
        return f"Column {column}: values are missing or null."
    examples = ", ".join(repr(value) for value in non_empty[:3])
    distinct = sorted(set(non_empty))
    pieces = [
        f"Column {column} has {len(non_empty)} non-empty training values.",
        f"Examples: {examples}.",
    ]
    if len(distinct) <= 20:
        pieces.append(
            "Observed canonical values: "
            + ", ".join(repr(value) for value in distinct)
            + "."
        )
    return " ".join(pieces)


def build_dkb_rules(
    dataset: BenchmarkDataset,
    manifest: SplitManifest,
    *,
    train_rows: Optional[Set[int]] = None,
) -> List[Rule]:
    train_rows = train_rows or row_indices_for_split(manifest, "train")
    rules: List[Rule] = []
    for column in dataset.paired_columns:
        all_values = dataset.clean_values_by_column.get(column, [])
        values = [
            all_values[index]
            for index in sorted(train_rows)
            if index < len(all_values)
        ]
        non_empty = [
            value for value in values if value.strip() and not _is_null_token(value)
        ]
        if not non_empty:
            continue

        rules.append(
            Rule(
                rule_id=_rule_id(dataset.name, column, "text", 0),
                column=column,
                dataset_scope=dataset.name,
                description=_policy_text(column, values),
                rule_type="textual",
                origin="clean_sample",
                status="active",
                metadata={
                    "source": "training_clean_sample",
                    "training_rows": len(values),
                },
            )
        )

        mode, share = _case_mode(non_empty)
        if mode is not None and share >= 0.95:
            rules.append(
                Rule(
                    rule_id=_rule_id(dataset.name, column, "case", 1),
                    column=column,
                    dataset_scope=dataset.name,
                    description=f"Normalize {column} to {mode} case.",
                    rule_type="executable",
                    transformation=TransformSpec(
                        kind="case_normalization", params={"mode": mode}
                    ),
                    origin="clean_sample",
                    status="active",
                    metadata={"source": "training_clean_sample"},
                )
            )

        parsed = [parse_single_number(value) for value in non_empty]
        numeric_values = [value for value, reason in parsed if value is not None]
        if len(numeric_values) >= max(3, int(0.95 * len(non_empty))):
            decimals = [
                _decimals(value)
                for value in non_empty
                if _decimals(value) is not None
            ]
            dominant_decimals = None
            if decimals:
                decimal_counts = Counter(decimals)
                candidate, count = decimal_counts.most_common(1)[0]
                if count / len(non_empty) >= 0.90:
                    dominant_decimals = candidate
            zero_pad = None
            if all(value.isdigit() and len(value) > 1 and value.startswith("0") for value in non_empty):
                lengths = {len(value) for value in non_empty}
                if len(lengths) == 1:
                    zero_pad = lengths.pop()
            if dominant_decimals is not None or zero_pad is not None:
                rules.append(
                    Rule(
                        rule_id=_rule_id(dataset.name, column, "numeric", 2),
                        column=column,
                        dataset_scope=dataset.name,
                        description=(
                            f"Format {column} as a number"
                            + (
                                f" with {dominant_decimals} decimals"
                                if dominant_decimals is not None
                                else ""
                            )
                            + (
                                f" zero-padded to width {zero_pad}"
                                if zero_pad is not None
                                else ""
                            )
                            + "."
                        ),
                        rule_type="executable",
                        transformation=TransformSpec(
                            kind="numeric_transformation",
                            params={
                                "scale": 1.0,
                                "decimals": dominant_decimals,
                                "zero_pad": zero_pad,
                                "output_unit": "",
                            },
                        ),
                        origin="clean_sample",
                        status="active",
                        metadata={"source": "training_clean_sample"},
                    )
                )

        distinct = sorted(set(non_empty))
        if 2 <= len(distinct) <= 60 and max(len(value) for value in distinct) <= 80:
            rules.append(
                Rule(
                    rule_id=_rule_id(dataset.name, column, "domain", 3),
                    column=column,
                    dataset_scope=dataset.name,
                    description=(
                        f"Values of {column} should be one of the observed "
                        f"canonical values ({len(distinct)} values)."
                    ),
                    rule_type="executable",
                    transformation=TransformSpec(
                        kind="domain_constraint",
                        params={
                            "allowed_values": distinct,
                            "snap_unique": True,
                            "max_edit_distance": 2,
                            "case_sensitive": False,
                        },
                    ),
                    origin="clean_sample",
                    status="active",
                    metadata={"source": "training_clean_sample"},
                )
            )
    return rules


def build_cl_cases(
    dataset: BenchmarkDataset,
    manifest: SplitManifest,
    *,
    cl_per_column: int = 20,
) -> List[Case]:
    cell_lookup = {cell.cell_id: cell for cell in dataset.cells}
    by_column: Dict[str, List[BenchmarkCell]] = {}
    for split_cell in manifest.cells:
        if split_cell.split != "train":
            continue
        cell = cell_lookup.get(split_cell.cell_id)
        if cell is not None:
            by_column.setdefault(cell.column, []).append(cell)

    cases: List[Case] = []
    for column, cells in sorted(by_column.items()):
        for cell in sorted(cells, key=lambda item: item.cell_id)[:cl_per_column]:
            cases.append(
                Case(
                    case_id=f"seed-{dataset.name}-{cell.cell_id}",
                    column=column,
                    dirty_value=cell.dirty_value,
                    corrected_value=cell.clean_value,
                    row_context=dict(cell.context),
                    dataset_scope=dataset.name,
                    validation_source="oracle_simulation",
                    reviewer_decision="accepted (benchmark reference)",
                    metadata={
                        "derived_from": "benchmark_clean_reference",
                        "split": "train",
                        "cell_id": cell.cell_id,
                    },
                )
            )
    return cases


def build_policy_texts(
    dataset: BenchmarkDataset,
    manifest: SplitManifest,
    *,
    train_rows: Optional[Set[int]] = None,
) -> Dict[str, str]:
    train_rows = train_rows or row_indices_for_split(manifest, "train")
    policy: Dict[str, str] = {}
    for column in dataset.paired_columns:
        all_values = dataset.clean_values_by_column.get(column, [])
        values = [
            all_values[index]
            for index in sorted(train_rows)
            if index < len(all_values)
        ]
        policy[column] = _policy_text(column, values)
    return policy


def build_knowledge_pools(
    dataset: BenchmarkDataset,
    manifest: SplitManifest,
    *,
    cl_per_column: int = 20,
) -> KnowledgePools:
    train_rows = row_indices_for_split(manifest, "train")
    rules = build_dkb_rules(dataset, manifest, train_rows=train_rows)
    cases = build_cl_cases(dataset, manifest, cl_per_column=cl_per_column)
    policy = build_policy_texts(dataset, manifest, train_rows=train_rows)
    return KnowledgePools(
        dataset=dataset.name,
        rules=rules,
        cases=cases,
        policy_text_by_column=policy,
        train_row_indices=sorted(train_rows),
        diagnostics={
            "rules_by_type": Counter(
                rule.rule_type for rule in rules
            ).most_common(),
            "cases_by_column": Counter(
                case.column for case in cases
            ).most_common(),
            "train_rows": len(train_rows),
        },
    )


def certify_rules_on_dev(
    rules: Sequence[Rule],
    dataset: BenchmarkDataset,
    manifest: SplitManifest,
) -> Tuple[List[Rule], Dict[str, Any]]:
    """Certify rules on the development split only.

    The certification gate is real: it is computed from development dirty cells
    and development clean values.  It is not copied from test results.
    """

    cell_lookup = {cell.cell_id: cell for cell in dataset.cells}
    dev_cells = [
        cell_lookup[item.cell_id]
        for item in manifest.cells
        if item.split == "dev" and item.cell_id in cell_lookup
    ]
    dev_rows = {cell.row_index for cell in dev_cells}
    certified_rules: List[Rule] = []
    diagnostics: Dict[str, Any] = {"checked": 0, "certified": 0}
    for rule in rules:
        if rule.transformation is None:
            certified_rules.append(rule.model_copy(deep=True))
            continue
        applications = 0
        correct = 0
        for cell in dev_cells:
            if normalise_column(cell.column) != normalise_column(rule.column):
                continue
            execution = execute_rules(
                [rule],
                cell.dirty_value,
                cell.context,
                column=cell.column,
                dataset=dataset.name,
            )
            if execution.status != "applied" or execution.value is None:
                continue
            applications += 1
            if execution.value == cell.clean_value:
                correct += 1

        clean_values = dataset.clean_values_by_column.get(rule.column, [])
        preservation_checked = 0
        preservation_violations = 0
        for row_index in sorted(dev_rows):
            if row_index >= len(clean_values):
                continue
            value = clean_values[row_index]
            if not rule_applies(
                rule,
                column=rule.column,
                dataset=dataset.name,
                value=value,
                context={},
            ):
                continue
            preservation_checked += 1
            result = apply_transformation(
                rule.transformation, value, {}, rule_id=rule.rule_id
            )
            if result.status == "applied" and result.value != value:
                preservation_violations += 1

        precision = correct / applications if applications else None
        certified = bool(
            applications >= 3
            and precision is not None
            and precision >= 0.95
            and preservation_checked > 0
            and preservation_violations == 0
        )
        updated = rule.model_copy(deep=True)
        updated.certification = {
            "certified": certified,
            "repair_precision": precision,
            "clean_value_preservation": preservation_violations == 0
            and preservation_checked > 0,
            "validation_source": "development_split",
            "applications": applications,
            "correct": correct,
            "preservation_checked": preservation_checked,
            "preservation_violations": preservation_violations,
        }
        diagnostics["checked"] += 1
        if certified:
            diagnostics["certified"] += 1
        certified_rules.append(updated)
    return certified_rules, diagnostics


__all__ = [
    "KnowledgePools",
    "build_cl_cases",
    "build_dkb_rules",
    "build_knowledge_pools",
    "build_policy_texts",
    "certify_rules_on_dev",
]
