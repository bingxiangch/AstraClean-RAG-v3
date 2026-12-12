"""Journal-extension research engine (Phase 1).

This package is intentionally independent of ``core`` so that it can be imported
and tested without initialising Qdrant or downloading a sentence-transformer
model.  The existing conference implementation remains untouched.
"""

from .models import (
    Case,
    Cell,
    DecisionTrace,
    ResearchRepairRequest,
    ResearchRepairResponse,
    Rule,
    TransformSpec,
)

__all__ = [
    "Case",
    "Cell",
    "DecisionTrace",
    "ResearchRepairRequest",
    "ResearchRepairResponse",
    "Rule",
    "TransformSpec",
]
