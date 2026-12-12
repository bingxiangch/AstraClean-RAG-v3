"""Bootstrap DKB rules from a clean CSV.

This preserves the useful conference feature of building an initial domain
knowledge base from clean data, without Qdrant or the old separate UI. Rules are
deterministic and inspectable; no LLM call is made.
"""

from __future__ import annotations

from collections import Counter
from typing import List, Optional

import pandas as pd

from .models import Rule, TransformSpec
from .rule_engine import normalise_column, parse_single_number

_NULL_TOKENS = {"", "null", "none", "n/a", "na", "nan", "empty", "unknown", "?"}


def _slug(column: str) -> str:
    return normalise_column(column)[:24] or "column"


def _rule_id(dataset: str, column: str, kind: str) -> str:
    return f"bootstrap-{dataset}-{_slug(column)}-{kind}"


def _values(series: pd.Series) -> List[str]:
    result = []
    for value in series.dropna().tolist():
        text = str(value).strip()
        if text and text.casefold() not in _NULL_TOKENS:
            result.append(text)
    return result


def _case_mode(values: List[str]) -> Optional[str]:
    counts = Counter()
    for value in values:
        if value.isupper():
            counts["upper"] += 1
        elif value.islower():
            counts["lower"] += 1
        elif value.istitle():
            counts["title"] += 1
    if not counts:
        return None
    mode, count = counts.most_common(1)[0]
    return mode if count / len(values) >= 0.95 else None


def _decimals(value: str) -> Optional[int]:
    if "." not in value:
        return None
    fraction = value.split(".", 1)[1]
    return len(fraction) if fraction.isdigit() else None


def bootstrap_rules_from_dataframe(df: pd.DataFrame, dataset: str) -> List[Rule]:
    rules: List[Rule] = []
    for column in df.columns:
        values = _values(df[column])
        if not values:
            continue
        distinct = sorted(set(values))
        examples = ", ".join(repr(value) for value in distinct[:5])
        rules.append(
            Rule(
                rule_id=_rule_id(dataset, column, "text"),
                column=str(column),
                dataset_scope=dataset,
                description=(
                    f"Column {column}: {len(values)} clean values; examples {examples}."
                ),
                rule_type="textual",
                origin="clean_sample",
                status="active",
                metadata={"source": "clean_csv_bootstrap"},
            )
        )

        mode = _case_mode(values)
        if mode is not None:
            rules.append(
                Rule(
                    rule_id=_rule_id(dataset, column, "case"),
                    column=str(column),
                    dataset_scope=dataset,
                    description=f"Normalize {column} to {mode} case.",
                    rule_type="executable",
                    transformation=TransformSpec(
                        kind="case_normalization", params={"mode": mode}
                    ),
                    origin="clean_sample",
                    status="active",
                    metadata={"source": "clean_csv_bootstrap"},
                )
            )

        parsed = [parse_single_number(value) for value in values]
        if sum(1 for number, _ in parsed if number is not None) >= max(
            3, int(0.95 * len(values))
        ):
            decimals = [_decimals(value) for value in values if _decimals(value) is not None]
            dominant_decimals = None
            if decimals:
                decimal, count = Counter(decimals).most_common(1)[0]
                if count / len(values) >= 0.90:
                    dominant_decimals = decimal
            zero_pad = None
            if all(
                value.isdigit() and len(value) > 1 and value.startswith("0")
                for value in values
            ):
                lengths = {len(value) for value in values}
                if len(lengths) == 1:
                    zero_pad = lengths.pop()
            if dominant_decimals is not None or zero_pad is not None:
                rules.append(
                    Rule(
                        rule_id=_rule_id(dataset, column, "numeric"),
                        column=str(column),
                        dataset_scope=dataset,
                        description=f"Format {column} as a number with the observed representation.",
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
                        metadata={"source": "clean_csv_bootstrap"},
                    )
                )

        if 2 <= len(distinct) <= 60 and max(len(value) for value in distinct) <= 80:
            rules.append(
                Rule(
                    rule_id=_rule_id(dataset, column, "domain"),
                    column=str(column),
                    dataset_scope=dataset,
                    description=f"Values of {column} should be one of the observed canonical values.",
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
                    metadata={"source": "clean_csv_bootstrap"},
                )
            )
    return rules


__all__ = ["bootstrap_rules_from_dataframe"]
