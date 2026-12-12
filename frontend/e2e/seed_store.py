"""Seed a fresh SQLite store for the Playwright UI test."""

import os
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from research.models import Case, ReviewDecision  # noqa: E402
from research.store import ResearchStore  # noqa: E402

DB_PATH = os.getenv("RESEARCH_DB", "/tmp/astraclean_e2e/research.db")
store = ResearchStore(DB_PATH)
for value in ["al", "ak", "az", "ca", "co", "ct", "de", "fl", "ga", "hi", "ia"]:
    case_id = f"e2e-{value}"
    if store.get_case(case_id) is None:
        store.save_case(
            Case(
                case_id=case_id,
                column="state",
                dirty_value=value,
                corrected_value=value.upper(),
                dataset_scope="demo",
                validation_source="human",
                reviewer_decision="accepted",
                metadata={"seed": "playwright"},
            )
        )
if store.get_review("e2e-review-1") is None:
    store.save_review(
        ReviewDecision(
            decision_id="e2e-review-1",
            run_id="e2e-seed",
            cell_id="pending-cell",
            column="state",
            dataset="demo",
            dirty_value="az",
            proposed_value="AZ",
            status="pending",
            review_reasons=["candidate is not supported by an applicable rule"],
            violations=["constraint_failed:r1:allowed_values"],
        )
    )
print("seeded", DB_PATH, "cases", len(store.list_cases(dataset="demo")))
store.close()
