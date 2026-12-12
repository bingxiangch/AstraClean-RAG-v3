"""JSONL decision-trace storage.

One run produces one append-only JSONL file.  A trace row contains the exact
evidence identifiers, candidates, verification profile and routing decision that
were available when the decision was made.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List

from .models import DecisionTrace

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")


class TraceStore:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    @staticmethod
    def validate_run_id(run_id: str) -> str:
        if not run_id or not _RUN_ID_RE.fullmatch(run_id):
            raise ValueError(
                "run_id must contain only letters, digits, '_' or '-' "
                "and be at most 128 characters"
            )
        return run_id

    def path_for(self, run_id: str) -> Path:
        return self.root / f"{self.validate_run_id(run_id)}.jsonl"

    def write(self, run_id: str, traces: Iterable[DecisionTrace]) -> Path:
        path = self.path_for(run_id)
        self.root.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for trace in traces:
                payload = trace.model_dump(mode="json")
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return path

    def read(self, run_id: str) -> List[DecisionTrace]:
        path = self.path_for(run_id)
        if not path.exists():
            return []
        traces: List[DecisionTrace] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid trace JSON: {exc.msg}"
                    ) from exc
                traces.append(DecisionTrace(**payload))
        return traces

    def exists(self, run_id: str) -> bool:
        return self.path_for(run_id).exists()
