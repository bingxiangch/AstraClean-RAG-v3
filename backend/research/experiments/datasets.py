"""Benchmark adapters for the journal evaluation protocol.

The adapters never invent data.  A dataset whose files are missing is returned
as unavailable and the runner records the missing dependency instead of
fabricating results.

Dirty and clean files are paired by row position after dropping fully empty
rows, or by an explicit key column when row counts differ.  Columns are paired
by a normalised name (case/underscore/punctuation insensitive), which handles
the Hospital dirty/clean header difference.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from pydantic import Field

from ..models import ResearchModel
from ..rule_engine import levenshtein, parse_quantity


class DatasetUnavailable(ValueError):
    """The dataset files or a required column are not available."""


class DatasetSpec(ResearchModel):
    name: str
    dirty_path: str
    clean_path: str
    entity_column: Optional[str] = None
    key_column: Optional[str] = None
    context_columns: List[str] = Field(default_factory=list)


class BenchmarkCell(ResearchModel):
    cell_id: str
    row_index: int
    column: str
    dirty_value: str
    clean_value: str
    context: Dict[str, str] = Field(default_factory=dict)
    error_class: str = "miscellaneous"
    error_group: str = "other"
    group_keys: List[str] = Field(default_factory=list)
    split: Optional[str] = None


class BenchmarkDataset(ResearchModel):
    name: str
    dirty_path: str
    clean_path: str
    entity_column: Optional[str] = None
    source_hashes: Dict[str, str] = Field(default_factory=dict)
    dirty_columns: List[str] = Field(default_factory=list)
    clean_columns: List[str] = Field(default_factory=list)
    paired_columns: List[str] = Field(default_factory=list)
    row_count: int = 0
    cells: List[BenchmarkCell] = Field(default_factory=list)
    clean_values_by_column: Dict[str, List[str]] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


NULL_TOKENS = {"", "null", "none", "n/a", "na", "nan", "empty", "unknown", "?"}
_DATE_RE = re.compile(r"^\d{1,4}[/-]\d{1,2}[/-]\d{1,4}$")

_ERROR_GROUPS = {
    "missing": "missing",
    "null_format": "convention",
    "date_format": "convention",
    "capitalization": "convention",
    "special_characters": "convention",
    "unit_format": "convention",
    "numeric_format": "convention",
    "token_reorder_subset": "convention",
    "abbreviation": "knowledge",
    "typo": "knowledge",
    "word_substitution": "knowledge",
    "miscellaneous": "other",
}


def normalise_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _normalise_value(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip())


def _tokens(value: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", value.casefold())


def classify_error(dirty: str, clean: str) -> str:
    dirty = "" if dirty is None else str(dirty)
    clean = "" if clean is None else str(clean)
    d_fold = dirty.strip().casefold()
    c_fold = clean.strip().casefold()
    d_null = d_fold in NULL_TOKENS
    c_null = c_fold in NULL_TOKENS
    if d_null and not c_null:
        return "missing"
    if d_null and c_null:
        return "null_format" if dirty != clean else "miscellaneous"
    if _DATE_RE.fullmatch(dirty.strip()) and _DATE_RE.fullmatch(clean.strip()):
        if dirty.strip() != clean.strip():
            return "date_format"
    if dirty.casefold() == clean.casefold():
        return "capitalization"
    if re.sub(r"[^A-Za-z0-9]", "", dirty).casefold() == re.sub(
        r"[^A-Za-z0-9]", "", clean
    ).casefold():
        return "special_characters"
    dirty_quantity = parse_quantity(dirty)
    clean_quantity = parse_quantity(clean)
    if dirty_quantity is not None and clean_quantity is not None:
        same_number = abs(dirty_quantity.value - clean_quantity.value) <= 1e-9 * max(
            1.0, abs(dirty_quantity.value), abs(clean_quantity.value)
        )
        if same_number and dirty_quantity.unit != clean_quantity.unit:
            return "unit_format"
        if same_number:
            return "numeric_format"
    dirty_tokens = _tokens(dirty)
    clean_tokens = _tokens(clean)
    if dirty_tokens and clean_tokens:
        dirty_multiset = sorted(dirty_tokens)
        clean_multiset = sorted(clean_tokens)
        if dirty_multiset == clean_multiset:
            return "token_reorder_subset"
        if set(dirty_tokens) < set(clean_tokens) or set(clean_tokens) < set(
            dirty_tokens
        ):
            return "token_reorder_subset"
        short, long = (
            (dirty_tokens, clean_tokens)
            if len(dirty_tokens) <= len(clean_tokens)
            else (clean_tokens, dirty_tokens)
        )
        if len(short) == len(long):
            abbreviations = 0
            for left, right in zip(short, long):
                if left == right:
                    continue
                if len(left) >= 2 and right.startswith(left):
                    abbreviations += 1
            if abbreviations and abbreviations == sum(
                1 for left, right in zip(short, long) if left != right
            ):
                return "abbreviation"
        if levenshtein(dirty.casefold(), clean.casefold()) <= 2:
            return "typo"
        if len(dirty_tokens) == len(clean_tokens):
            return "word_substitution"
    return "miscellaneous"


def error_group(error_class: str) -> str:
    return _ERROR_GROUPS.get(error_class, "other")


def _drop_empty_rows(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.replace(r"^\s*$", pd.NA, regex=True)
    return cleaned.dropna(how="all").reset_index(drop=True)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _column_maps(frame: pd.DataFrame, label: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for column in frame.columns:
        key = normalise_name(column)
        if key in mapping:
            raise DatasetUnavailable(
                f"{label} has columns that collide after normalisation: "
                f"{mapping[key]!r} and {column!r}"
            )
        mapping[key] = column
    return mapping


def _align_frames(
    dirty: pd.DataFrame,
    clean: pd.DataFrame,
    key_column: Optional[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    warnings: List[str] = []
    if len(dirty) == len(clean):
        return dirty.reset_index(drop=True), clean.reset_index(drop=True), warnings

    if key_column:
        dirty_key = key_column
        clean_key = key_column
        if dirty_key not in dirty.columns or clean_key not in clean.columns:
            dirty_candidates = [
                column
                for column in dirty.columns
                if normalise_name(column) == normalise_name(key_column)
            ]
            clean_candidates = [
                column
                for column in clean.columns
                if normalise_name(column) == normalise_name(key_column)
            ]
            if not dirty_candidates or not clean_candidates:
                raise DatasetUnavailable(
                    f"key column {key_column!r} is missing from dirty/clean files"
                )
            dirty_key = dirty_candidates[0]
            clean_key = clean_candidates[0]
        if clean[dirty_key].duplicated().any():
            raise DatasetUnavailable(
                f"key column {key_column!r} is not unique in the clean file"
            )
        clean_indexed = clean.set_index(clean_key)
        missing = [value for value in dirty[dirty_key] if value not in clean_indexed.index]
        if missing:
            raise DatasetUnavailable(
                f"{len(missing)} dirty keys are missing from the clean file"
            )
        aligned_clean = clean_indexed.loc[dirty[dirty_key]].reset_index(drop=True)
        return dirty.reset_index(drop=True), aligned_clean, warnings

    raise DatasetUnavailable(
        f"dirty file has {len(dirty)} rows and clean file has {len(clean)}; "
        "provide a key_column or a dataset whose files are position-paired"
    )


def load_benchmark_dataset(
    spec: DatasetSpec, *, base_dir: str | Path | None = None
) -> BenchmarkDataset:
    base = Path(base_dir) if base_dir is not None else Path(".")
    dirty_path = Path(spec.dirty_path)
    clean_path = Path(spec.clean_path)
    if not dirty_path.is_absolute():
        dirty_path = base / dirty_path
    if not clean_path.is_absolute():
        clean_path = base / clean_path
    if not dirty_path.exists() or not clean_path.exists():
        raise DatasetUnavailable(
            f"dataset {spec.name!r} is unavailable: "
            f"{dirty_path} / {clean_path}"
        )

    dirty = _drop_empty_rows(
        pd.read_csv(dirty_path, dtype=str, keep_default_na=False)
    )
    clean = _drop_empty_rows(
        pd.read_csv(clean_path, dtype=str, keep_default_na=False)
    )
    dirty, clean, warnings = _align_frames(dirty, clean, spec.key_column)
    dirty_map = _column_maps(dirty, f"{spec.name} dirty")
    clean_map = _column_maps(clean, f"{spec.name} clean")

    paired_keys = sorted(set(dirty_map) & set(clean_map))
    if not paired_keys:
        raise DatasetUnavailable(f"dataset {spec.name!r} has no paired columns")
    unpaired_dirty = [
        column
        for key, column in dirty_map.items()
        if key not in clean_map
    ]
    unpaired_clean = [
        column
        for key, column in clean_map.items()
        if key not in dirty_map
    ]
    if unpaired_dirty:
        warnings.append(
            "unpaired dirty columns are not evaluated: "
            + ", ".join(sorted(unpaired_dirty))
        )
    if unpaired_clean:
        warnings.append(
            "unpaired clean columns are ignored: "
            + ", ".join(sorted(unpaired_clean))
        )
    paired: List[Tuple[str, str]] = [
        (dirty_map[key], clean_map[key]) for key in paired_keys
    ]
    paired_names = [dirty_column for dirty_column, _ in paired]

    entity_key = normalise_name(spec.entity_column) if spec.entity_column else None
    if entity_key and entity_key not in dirty_map:
        warnings.append(
            f"entity column {spec.entity_column!r} was not found; "
            "grouping falls back to row and dirty-value keys"
        )
        entity_key = None

    context_keys = [normalise_name(column) for column in spec.context_columns]
    context_keys = [key for key in context_keys if key in dirty_map]

    clean_values_by_column: Dict[str, List[str]] = {
        dirty_column: [str(value) for value in clean[clean_column].tolist()]
        for dirty_column, clean_column in paired
    }

    cells: List[BenchmarkCell] = []
    for row_index in range(len(dirty)):
        dirty_row = dirty.iloc[row_index]
        clean_row = clean.iloc[row_index]
        for dirty_column, clean_column in paired:
            dirty_value = str(dirty_row[dirty_column])
            clean_value = str(clean_row[clean_column])
            if _normalise_value(dirty_value) == _normalise_value(clean_value):
                continue

            context: Dict[str, str] = {}
            if entity_key and entity_key in dirty_map:
                entity_column = dirty_map[entity_key]
                entity_value = str(dirty_row[entity_column])
                if entity_value.strip():
                    context[entity_column] = entity_value
            for key in context_keys:
                column = dirty_map[key]
                if column == dirty_column:
                    continue
                value = str(dirty_row[column])
                if value.strip():
                    context.setdefault(column, value)
            # Add a small amount of row context without pulling reference
            # values from the clean file.
            for dirty_column_other in dirty.columns:
                if len(context) >= 5:
                    break
                if dirty_column_other == dirty_column:
                    continue
                value = str(dirty_row[dirty_column_other])
                if value.strip():
                    context.setdefault(dirty_column_other, value)

            group_keys = [
                f"row:{spec.name}:{row_index}",
                f"dirty:{spec.name}:{normalise_name(dirty_column)}:{_normalise_value(dirty_value).casefold()}",
            ]
            if entity_key and entity_key in dirty_map:
                entity_value = str(dirty_row[dirty_map[entity_key]]).strip()
                if entity_value:
                    group_keys.append(
                        f"entity:{spec.name}:{entity_value.casefold()}"
                    )
            error_class = classify_error(dirty_value, clean_value)
            cells.append(
                BenchmarkCell(
                    cell_id=f"{spec.name}:{row_index}:{dirty_column}",
                    row_index=row_index,
                    column=dirty_column,
                    dirty_value=dirty_value,
                    clean_value=clean_value,
                    context=context,
                    error_class=error_class,
                    error_group=error_group(error_class),
                    group_keys=group_keys,
                )
            )

    return BenchmarkDataset(
        name=spec.name,
        dirty_path=str(dirty_path),
        clean_path=str(clean_path),
        entity_column=(
            dirty_map[entity_key] if entity_key and entity_key in dirty_map else None
        ),
        source_hashes={
            "dirty": _file_hash(dirty_path),
            "clean": _file_hash(clean_path),
        },
        dirty_columns=list(dirty.columns),
        clean_columns=list(clean.columns),
        paired_columns=paired_names,
        row_count=len(dirty),
        cells=cells,
        clean_values_by_column=clean_values_by_column,
        warnings=warnings,
    )


def default_dataset_specs(base_dir: str | Path) -> Dict[str, DatasetSpec]:
    """Known benchmark locations.  Missing files remain unavailable."""

    base = Path(base_dir)
    return {
        "beers": DatasetSpec(
            name="beers",
            dirty_path=str(base / "testdata" / "beers" / "dirty.csv"),
            clean_path=str(base / "testdata" / "beers" / "clean.csv"),
            entity_column="brewery_id",
            context_columns=["brewery_name", "city", "state"],
        ),
        "hospital": DatasetSpec(
            name="hospital",
            dirty_path=str(base / "testdata" / "hospital" / "dirty.csv"),
            clean_path=str(base / "testdata" / "hospital" / "clean.csv"),
            entity_column="provider_number",
            context_columns=["name", "city", "state", "zip"],
        ),
        "tax": DatasetSpec(
            name="tax",
            dirty_path=str(base / "testdata" / "tax" / "dirty.csv"),
            clean_path=str(base / "testdata" / "tax" / "clean.csv"),
            context_columns=["city", "state", "zip"],
        ),
        "rayyan": DatasetSpec(
            name="rayyan",
            dirty_path=str(base / "testdata" / "rayyan" / "dirty.csv"),
            clean_path=str(base / "testdata" / "rayyan" / "clean.csv"),
        ),
        "addresstable": DatasetSpec(
            name="addresstable",
            dirty_path=str(base / "testdata" / "AddressTable" / "slice_us_dirty_100.csv"),
            clean_path=str(base / "testdata" / "AddressTable" / "slice_us_clean.csv"),
            entity_column="id",
            key_column="id",
            context_columns=["country_code", "locality", "region"],
        ),
    }


__all__ = [
    "BenchmarkCell",
    "BenchmarkDataset",
    "DatasetSpec",
    "DatasetUnavailable",
    "classify_error",
    "default_dataset_specs",
    "error_group",
    "load_benchmark_dataset",
    "normalise_name",
]
