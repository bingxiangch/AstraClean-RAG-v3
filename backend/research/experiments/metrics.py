"""Metrics, risk--coverage analysis and paired statistics for experiments."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import Field

from ..models import ResearchModel


class Prediction(ResearchModel):
    dataset: str
    cell_id: str
    group_id: str = ""
    column: str
    dirty_value: str
    gold_value: str
    predicted_value: Optional[str] = None
    routing: str = "review"
    score: float = 0.0
    strategy: str = ""
    model_id: Optional[str] = None
    model_profile: Optional[str] = None
    prompt_version: str = "unknown"
    knowledge_condition: Optional[str] = None
    knowledge_config: Optional[str] = None
    snapshot_id: Optional[str] = None
    mediation_state: Optional[str] = None
    justification: str = ""
    unsupported: bool = False
    rule_support: str = "absent"
    case_support: str = "absent"
    semantic_risk: str = "none"
    routing_reason: str = ""
    retrieved_rule_ids: List[str] = Field(default_factory=list)
    retrieved_case_ids: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    prompt_texts: List[str] = Field(default_factory=list)
    error_class: str = "miscellaneous"
    review_reasons: List[str] = Field(default_factory=list)
    violations: List[str] = Field(default_factory=list)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    mock: bool = False


def _correct(prediction: Prediction) -> bool:
    return prediction.predicted_value is not None and (
        prediction.predicted_value == prediction.gold_value
    )


def risk_coverage_curve(
    predictions: Sequence[Prediction],
    *,
    points: int = 101,
) -> List[Dict[str, float]]:
    """Risk among the top-coverage predictions ranked by routing score."""

    if not predictions:
        return []
    ordered = sorted(predictions, key=lambda item: (-item.score, item.cell_id))
    curve = [{"coverage": 0.0, "risk": 0.0}]
    correct = 0
    for index, prediction in enumerate(ordered, start=1):
        correct += 1 if _correct(prediction) else 0
        curve.append(
            {
                "coverage": index / len(ordered),
                "risk": 1.0 - correct / index,
            }
        )
    if points <= 2:
        return curve
    # Downsample for reporting while keeping the full curve available.
    step = max(1, len(curve) // points)
    sampled = curve[::step]
    if sampled[-1]["coverage"] != 1.0:
        sampled.append(curve[-1])
    return sampled


def aurc(predictions: Sequence[Prediction]) -> float:
    """Area under the risk--coverage curve (lower is better)."""

    curve = risk_coverage_curve(predictions, points=0)
    if len(curve) < 2:
        return 0.0
    area = 0.0
    for previous, current in zip(curve, curve[1:]):
        width = current["coverage"] - previous["coverage"]
        area += width * (previous["risk"] + current["risk"]) / 2.0
    return area


def risk_at_coverage(
    predictions: Sequence[Prediction], coverage: float = 0.70
) -> Optional[float]:
    if not predictions:
        return None
    coverage = min(1.0, max(0.0, coverage))
    ordered = sorted(predictions, key=lambda item: (-item.score, item.cell_id))
    n_accept = max(1, int(round(len(ordered) * coverage)))
    accepted = ordered[:n_accept]
    return 1.0 - sum(1 for item in accepted if _correct(item)) / len(accepted)


def _basic_metrics(predictions: Sequence[Prediction]) -> Dict[str, Any]:
    total = len(predictions)
    if total == 0:
        return {
            "total": 0,
            "correct": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "review_rate": None,
            "accepted_accuracy": None,
            "incorrect_accepted": 0,
            "wrong_repair_capture": None,
            "risk_at_70": None,
            "aurc": None,
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": 0.0,
        }
    correct = sum(1 for item in predictions if _correct(item))
    # An echo of the dirty value is an abstention, not a changed-value
    # suggestion (paper metric definition).
    changed = [
        item
        for item in predictions
        if item.predicted_value is not None
        and item.predicted_value != item.dirty_value
    ]
    correct_changed = sum(1 for item in changed if _correct(item))
    precision = correct_changed / len(changed) if changed else 0.0
    recall = correct / total
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    reviewed = [item for item in predictions if item.routing == "review"]
    accepted = [item for item in predictions if item.routing != "review"]
    accepted_correct = sum(1 for item in accepted if _correct(item))
    wrong = [item for item in predictions if not _correct(item)]
    wrong_reviewed = sum(1 for item in wrong if item.routing == "review")
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "review_rate": len(reviewed) / total,
        "accepted_accuracy": (
            accepted_correct / len(accepted) if accepted else None
        ),
        "incorrect_accepted": sum(
            1 for item in accepted if not _correct(item)
        ),
        "wrong_repair_capture": (
            wrong_reviewed / len(wrong) if wrong else None
        ),
        "risk_at_70": risk_at_coverage(predictions, 0.70),
        "aurc": aurc(predictions),
        "llm_calls": sum(item.llm_calls for item in predictions),
        "input_tokens": sum(item.input_tokens for item in predictions),
        "output_tokens": sum(item.output_tokens for item in predictions),
        "latency_ms": round(
            sum(item.latency_ms for item in predictions), 3
        ),
    }


def compute_metrics(predictions: Sequence[Prediction]) -> Dict[str, Any]:
    metrics = _basic_metrics(predictions)
    metrics["by_dataset"] = {
        key: _basic_metrics(group)
        for key, group in _group_by(predictions, lambda item: item.dataset).items()
    }
    metrics["by_column"] = {
        key: _basic_metrics(group)
        for key, group in _group_by(
            predictions, lambda item: f"{item.dataset}:{item.column}"
        ).items()
    }
    metrics["by_error_class"] = {
        key: _basic_metrics(group)
        for key, group in _group_by(
            predictions, lambda item: item.error_class
        ).items()
    }
    metrics["by_knowledge_condition"] = {
        key: _basic_metrics(group)
        for key, group in _group_by(
            predictions, lambda item: item.knowledge_condition or "unknown"
        ).items()
    }
    metrics["by_mediation_state"] = {
        key: _basic_metrics(group)
        for key, group in _group_by(
            predictions, lambda item: item.mediation_state or "not_applicable"
        ).items()
    }
    return metrics


def _group_by(
    predictions: Sequence[Prediction], key_fn
) -> Dict[str, List[Prediction]]:
    groups: Dict[str, List[Prediction]] = defaultdict(list)
    for item in predictions:
        groups[str(key_fn(item))].append(item)
    return dict(groups)


def dual_source_gain(
    none_accuracy: float,
    dkb_accuracy: float,
    cl_accuracy: float,
    both_accuracy: float,
) -> Dict[str, float]:
    return {
        "dual_gain_over_best_single": both_accuracy
        - max(dkb_accuracy, cl_accuracy),
        "interaction": both_accuracy
        - dkb_accuracy
        - cl_accuracy
        + none_accuracy,
    }


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------


def mcnemar_test(
    predictions_a: Sequence[Prediction],
    predictions_b: Sequence[Prediction],
) -> Dict[str, Any]:
    a_by_cell = {item.cell_id: _correct(item) for item in predictions_a}
    b_by_cell = {item.cell_id: _correct(item) for item in predictions_b}
    common = sorted(set(a_by_cell) & set(b_by_cell))
    b = sum(1 for cell in common if a_by_cell[cell] and not b_by_cell[cell])
    c = sum(1 for cell in common if not a_by_cell[cell] and b_by_cell[cell])
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        extreme = min(b, c)
        probability = sum(
            math.comb(n, k) for k in range(0, extreme + 1)
        ) / (2**n)
        p_value = min(1.0, 2 * probability)
    return {
        "cells": len(common),
        "a_only_correct": b,
        "b_only_correct": c,
        "statistic": (abs(b - c) - 1) ** 2 / n if n else 0.0,
        "p_value": p_value,
    }


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, (index, value) in enumerate(indexed):
        candidate = min(1.0, (len(p_values) - rank) * value)
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def _accuracy(predictions: Sequence[Prediction]) -> Optional[float]:
    if not predictions:
        return None
    return sum(1 for item in predictions if _correct(item)) / len(predictions)


def cluster_bootstrap_ci(
    predictions_a: Sequence[Prediction],
    predictions_b: Sequence[Prediction],
    *,
    group_key: str = "group_id",
    resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Bootstrap CI for accuracy_a - accuracy_b, resampling groups."""

    a_by_cell = {item.cell_id: item for item in predictions_a}
    b_by_cell = {item.cell_id: item for item in predictions_b}
    common = sorted(set(a_by_cell) & set(b_by_cell))
    groups: Dict[str, List[str]] = defaultdict(list)
    for cell_id in common:
        group = getattr(a_by_cell[cell_id], group_key, "") or cell_id
        groups[group].append(cell_id)
    group_ids = sorted(groups)
    observed = (_accuracy([a_by_cell[c] for c in common]) or 0.0) - (
        _accuracy([b_by_cell[c] for c in common]) or 0.0
    )
    if len(group_ids) < 2:
        return {
            "difference": observed,
            "ci_low": None,
            "ci_high": None,
            "resamples": resamples,
            "groups": len(group_ids),
        }
    rng = random.Random(seed)
    samples: List[float] = []
    for _ in range(resamples):
        picked = [
            rng.choice(group_ids) for _ in range(len(group_ids))
        ]
        cell_ids: List[str] = []
        for group in picked:
            cell_ids.extend(groups[group])
        if not cell_ids:
            continue
        a_correct = sum(
            1 for cell in cell_ids if _correct(a_by_cell[cell])
        )
        b_correct = sum(
            1 for cell in cell_ids if _correct(b_by_cell[cell])
        )
        samples.append((a_correct - b_correct) / len(cell_ids))
    samples.sort()
    alpha = (1.0 - confidence) / 2.0
    low = samples[int(alpha * (len(samples) - 1))]
    high = samples[int((1 - alpha) * (len(samples) - 1))]
    return {
        "difference": observed,
        "ci_low": low,
        "ci_high": high,
        "resamples": resamples,
        "groups": len(group_ids),
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def write_predictions_jsonl(
    predictions: Iterable[Prediction], path: str | Path
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(
                json.dumps(
                    prediction.model_dump(mode="json"), ensure_ascii=False
                )
                + "\n"
            )
    return path


def write_predictions_csv(
    predictions: Sequence[Prediction], path: str | Path
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not predictions:
        path.write_text("", encoding="utf-8")
        return path
    fields = list(predictions[0].model_dump(mode="json").keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for prediction in predictions:
            writer.writerow(prediction.model_dump(mode="json"))
    return path


def write_metrics_json(metrics: Dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def plot_risk_coverage(
    curves: Dict[str, Sequence[Prediction]], path: str | Path
) -> Optional[Path]:
    """Save a risk--coverage plot when matplotlib is available."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 4))
    for label, predictions in curves.items():
        curve = risk_coverage_curve(predictions, points=0)
        axis.plot(
            [point["coverage"] for point in curve],
            [point["risk"] for point in curve],
            label=label,
        )
    axis.set_xlabel("Coverage")
    axis.set_ylabel("Risk")
    axis.set_title("Risk--coverage")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


__all__ = [
    "Prediction",
    "aurc",
    "cluster_bootstrap_ci",
    "compute_metrics",
    "dual_source_gain",
    "holm_adjust",
    "mcnemar_test",
    "plot_risk_coverage",
    "risk_at_coverage",
    "risk_coverage_curve",
    "write_metrics_json",
    "write_predictions_csv",
    "write_predictions_jsonl",
]
