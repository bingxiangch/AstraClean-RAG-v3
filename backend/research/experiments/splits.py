"""Reproducible grouped train/dev/test split manifests.

Two grouping strategies are built and the one with more usable dev/test cells is
selected deterministically:

* **entity groups** -- all cells of an entity stay together; dev/test cells
  whose dirty value also occurs in train are excluded;
* **dirty-value groups** -- all cells sharing a column/dirty value stay
  together; dev/test cells sharing a row or entity with train/dev are excluded.

Both strategies keep a cell out of more than one split and remove duplicate
dirty values from evaluation.  Excluded cells remain in the manifest for audit.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set

from pydantic import Field

from ..models import ResearchModel, utc_now
from ..rule_engine import normalise_column
from .datasets import BenchmarkCell, BenchmarkDataset


class SplitError(ValueError):
    pass


class SplitCell(ResearchModel):
    cell_id: str
    split: str
    group_id: str
    group_keys: List[str] = Field(default_factory=list)
    row_index: int
    column: str
    error_class: str = "miscellaneous"
    excluded_reason: Optional[str] = None


class SplitManifest(ResearchModel):
    dataset: str
    seed: str
    strategy: str = ""
    fractions: Dict[str, float] = Field(
        default_factory=lambda: {"train": 0.6, "dev": 0.2, "test": 0.2}
    )
    source_hashes: Dict[str, str] = Field(default_factory=dict)
    cells: List[SplitCell] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


def _dirty_key(cell: BenchmarkCell, dataset: BenchmarkDataset) -> str:
    return (
        f"dirty:{dataset.name}:{normalise_column(cell.column)}:"
        f"{str(cell.dirty_value).strip().casefold()}"
    )


def _row_key(cell: BenchmarkCell, dataset: BenchmarkDataset) -> str:
    return f"row:{dataset.name}:{cell.row_index}"


def _entity_key(cell: BenchmarkCell, dataset: BenchmarkDataset) -> Optional[str]:
    if not dataset.entity_column:
        return None
    value = cell.context.get(dataset.entity_column)
    if value is None or not str(value).strip():
        return None
    return f"entity:{dataset.name}:{str(value).strip().casefold()}"


def _key_groups(
    dataset: BenchmarkDataset, key_fn: Callable[[BenchmarkCell], Optional[str]]
) -> Optional[Dict[str, List[BenchmarkCell]]]:
    groups: Dict[str, List[BenchmarkCell]] = {}
    for cell in dataset.cells:
        key = key_fn(cell)
        if key is None:
            return None
        groups.setdefault(key, []).append(cell)
    return groups


def _assign_groups(
    groups: Dict[str, List[BenchmarkCell]],
    *,
    seed: str,
    fractions: Dict[str, float],
) -> Dict[str, str]:
    group_ids = sorted(
        groups,
        key=lambda group: hashlib.sha256(
            f"{seed}|{group}".encode("utf-8")
        ).hexdigest(),
    )
    n = len(group_ids)
    if n < 3:
        raise SplitError(f"only {n} independent groups; at least 3 are required")
    n_train = max(1, int(round(n * fractions["train"])))
    n_dev = max(1, int(round(n * fractions["dev"])))
    if n_train + n_dev >= n:
        n_train = max(1, n - 2)
        n_dev = 1
    assignment: Dict[str, str] = {}
    for index, group in enumerate(group_ids):
        if index < n_train:
            assignment[group] = "train"
        elif index < n_train + n_dev:
            assignment[group] = "dev"
        else:
            assignment[group] = "test"
    return assignment


def _make_split_cells(
    groups: Dict[str, List[BenchmarkCell]],
    assignment: Dict[str, str],
) -> List[SplitCell]:
    cells: List[SplitCell] = []
    for group, group_cells in groups.items():
        for cell in group_cells:
            cells.append(
                SplitCell(
                    cell_id=cell.cell_id,
                    split=assignment[group],
                    group_id=group,
                    group_keys=list(cell.group_keys) + [group],
                    row_index=cell.row_index,
                    column=cell.column,
                    error_class=cell.error_class,
                )
            )
    return cells


def _exclude_matching_keys(
    cells: List[SplitCell],
    *,
    key_prefix: str,
    source_splits: Sequence[str],
    target_splits: Sequence[str],
    reason: str,
) -> int:
    keys: Set[str] = {
        key
        for cell in cells
        if cell.split in source_splits
        for key in cell.group_keys
        if key.startswith(key_prefix)
    }
    excluded = 0
    for cell in cells:
        if cell.split not in target_splits:
            continue
        if any(
            key in keys
            for key in cell.group_keys
            if key.startswith(key_prefix)
        ):
            cell.split = "excluded"
            cell.excluded_reason = reason
            excluded += 1
    return excluded


def _finalize(
    dataset: BenchmarkDataset,
    cells: List[SplitCell],
    *,
    seed: str,
    strategy: str,
    fractions: Dict[str, float],
    extra_warnings: Sequence[str],
) -> SplitManifest:
    warnings = list(dataset.warnings) + list(extra_warnings)
    counts = {
        split: sum(1 for cell in cells if cell.split == split)
        for split in ("train", "dev", "test", "excluded")
    }
    if counts["test"] == 0 or counts["dev"] == 0:
        raise SplitError(
            f"strategy {strategy} produced no usable dev/test cells "
            f"({counts}); try another seed or more data"
        )
    warnings.append(
        f"split strategy={strategy}; counts={counts}"
    )
    manifest = SplitManifest(
        dataset=dataset.name,
        seed=seed,
        strategy=strategy,
        fractions=fractions,
        source_hashes=dict(dataset.source_hashes),
        cells=cells,
        warnings=warnings,
    )
    assert_no_leakage(manifest)
    return manifest


def _entity_strategy(
    dataset: BenchmarkDataset,
    *,
    seed: str,
    fractions: Dict[str, float],
) -> Optional[SplitManifest]:
    if not dataset.entity_column:
        return None
    groups = _key_groups(
        dataset, lambda cell: _entity_key(cell, dataset)
    )
    if groups is None or len(groups) < 3:
        return None
    assignment = _assign_groups(groups, seed=seed, fractions=fractions)
    cells = _make_split_cells(groups, assignment)
    _exclude_matching_keys(
        cells,
        key_prefix=f"dirty:{dataset.name}:",
        source_splits=("train",),
        target_splits=("dev", "test"),
        reason="dirty value appears in train",
    )
    # Recompute dev keys after the first exclusion, then exclude test overlap.
    _exclude_matching_keys(
        cells,
        key_prefix=f"dirty:{dataset.name}:",
        source_splits=("train", "dev"),
        target_splits=("test",),
        reason="dirty value appears in train/dev",
    )
    return _finalize(
        dataset,
        cells,
        seed=seed,
        strategy="entity",
        fractions=fractions,
        extra_warnings=[],
    )


def _dirty_strategy(
    dataset: BenchmarkDataset,
    *,
    seed: str,
    fractions: Dict[str, float],
) -> Optional[SplitManifest]:
    groups = _key_groups(dataset, lambda cell: _dirty_key(cell, dataset))
    if groups is None or len(groups) < 3:
        return None
    assignment = _assign_groups(groups, seed=seed, fractions=fractions)
    cells = _make_split_cells(groups, assignment)
    # A dirty value cannot cross splits by construction.  Exclude row and
    # entity overlap with train, then with dev.
    for prefix in (f"row:{dataset.name}:", f"entity:{dataset.name}:"):
        _exclude_matching_keys(
            cells,
            key_prefix=prefix,
            source_splits=("train",),
            target_splits=("dev", "test"),
            reason="row/entity appears in train",
        )
    for prefix in (f"row:{dataset.name}:", f"entity:{dataset.name}:"):
        _exclude_matching_keys(
            cells,
            key_prefix=prefix,
            source_splits=("train", "dev"),
            target_splits=("test",),
            reason="row/entity appears in train/dev",
        )
    return _finalize(
        dataset,
        cells,
        seed=seed,
        strategy="dirty",
        fractions=fractions,
        extra_warnings=[],
    )


def build_split_manifest(
    dataset: BenchmarkDataset,
    *,
    seed: str = "split-v1",
    fractions: Optional[Dict[str, float]] = None,
) -> SplitManifest:
    fractions = dict(fractions or {"train": 0.6, "dev": 0.2, "test": 0.2})
    if set(fractions) != {"train", "dev", "test"}:
        raise SplitError("fractions must define train, dev and test")
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-6:
        raise SplitError(f"split fractions must sum to 1.0, got {total}")

    candidates: List[SplitManifest] = []
    errors: List[str] = []
    for builder in (_entity_strategy, _dirty_strategy):
        try:
            manifest = builder(dataset, seed=seed, fractions=fractions)
        except SplitError as exc:
            errors.append(str(exc))
            continue
        if manifest is not None:
            candidates.append(manifest)
    if not candidates:
        raise SplitError(
            "no split strategy produced a usable manifest: " + "; ".join(errors)
        )

    def score(manifest: SplitManifest) -> tuple:
        counts = {
            split: sum(1 for cell in manifest.cells if cell.split == split)
            for split in ("dev", "test")
        }
        return (counts["test"], counts["dev"])

    return max(candidates, key=score)


def _manifest_dirty_key(cell: SplitCell, dataset: BenchmarkDataset) -> Optional[str]:
    prefix = f"dirty:{dataset.name}:"
    for key in cell.group_keys:
        if key.startswith(prefix):
            return key
    return None


def assert_no_leakage(manifest: SplitManifest) -> None:
    cell_ids = set()
    key_splits: Dict[str, set] = {}
    for cell in manifest.cells:
        if cell.cell_id in cell_ids:
            raise SplitError(f"duplicate cell id: {cell.cell_id}")
        cell_ids.add(cell.cell_id)
        if cell.split == "excluded":
            continue
        for key in cell.group_keys:
            key_splits.setdefault(key, set()).add(cell.split)
    leaking = [key for key, splits in key_splits.items() if len(splits) > 1]
    if leaking:
        raise SplitError(
            "split leakage detected for group keys: "
            + ", ".join(sorted(leaking)[:5])
        )


def cells_for_split(
    manifest: SplitManifest, split: str
) -> List[SplitCell]:
    return [cell for cell in manifest.cells if cell.split == split]


def row_indices_for_split(manifest: SplitManifest, split: str) -> set:
    return {cell.row_index for cell in manifest.cells if cell.split == split}


def save_manifest(manifest: SplitManifest, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def load_manifest(path: str | Path) -> SplitManifest:
    return SplitManifest(**json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = [
    "SplitCell",
    "SplitError",
    "SplitManifest",
    "assert_no_leakage",
    "build_split_manifest",
    "cells_for_split",
    "load_manifest",
    "row_indices_for_split",
    "save_manifest",
]
