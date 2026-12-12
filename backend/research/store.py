"""SQLite-backed persistence for rules, cases, candidates, reviews and audit.

The conference prototype stores knowledge in Qdrant collections and JSONL
files.  The journal extension adds a small local SQLite store for the things
that must survive a restart and be auditable:

* the active DKB and validated CL (also usable as a retrieval source);
* discovered rule candidates and validation reports;
* reviewer decisions, including pending review-queue items;
* an append-only audit history of approvals, edits, disablements and
  revocations.

The store is additive and uses only the Python standard library.  It does not
replace the existing conference storage.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from .models import (
    AuditEvent,
    Case,
    ConfirmedValue,
    ReviewDecision,
    Rule,
    RuleCandidate,
    StoreStats,
    utc_now,
)
from .rule_engine import normalise_column, normalise_dataset

SCHEMA_VERSION = 2


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(model: Any) -> str:
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False)


def _event_id() -> str:
    return uuid.uuid4().hex


class ResearchStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._memory_conn: Optional[sqlite3.Connection] = None
        if self.db_path == ":memory:":
            self._memory_conn = sqlite3.connect(
                ":memory:", check_same_thread=False
            )
            self._memory_conn.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    # -- connection / schema -------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            if self._memory_conn is None:
                conn.close()

    def migrate(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rules (
                    rule_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL,
                    column_key TEXT NOT NULL,
                    dataset_key TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_rules_status
                    ON rules(status);
                CREATE INDEX IF NOT EXISTS idx_rules_scope
                    ON rules(dataset_key, column_key, status);

                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL,
                    column_key TEXT NOT NULL,
                    dataset_key TEXT NOT NULL,
                    validation_source TEXT NOT NULL,
                    covered_by_rule TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cases_scope
                    ON cases(dataset_key, column_key, status);

                CREATE TABLE IF NOT EXISTS confirmed_values (
                    confirmed_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL,
                    column_key TEXT NOT NULL,
                    dataset_key TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_confirmed_scope
                    ON confirmed_values(dataset_key, column_key, status);

                CREATE TABLE IF NOT EXISTS candidates (
                    candidate_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL,
                    column_key TEXT NOT NULL,
                    dataset_key TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_candidates_status
                    ON candidates(status);
                CREATE INDEX IF NOT EXISTS idx_candidates_scope
                    ON candidates(dataset_key, column_key, status);

                CREATE TABLE IF NOT EXISTS reviews (
                    decision_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL,
                    run_id TEXT,
                    cell_id TEXT,
                    column_key TEXT NOT NULL,
                    dataset_key TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reviews_status
                    ON reviews(status);
                CREATE INDEX IF NOT EXISTS idx_reviews_cell
                    ON reviews(run_id, cell_id);

                CREATE TABLE IF NOT EXISTS audit (
                    event_id TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_entity
                    ON audit(entity_type, entity_id);
                """
            )
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
            else:
                version = int(row["value"])
                if version > SCHEMA_VERSION:
                    raise RuntimeError(
                        f"database schema version {version} is newer than "
                        f"supported version {SCHEMA_VERSION}"
                    )
                # Future additive migrations go here.  Version 1 is the
                # initial schema; ``CREATE TABLE IF NOT EXISTS`` above makes
                # opening an existing v1 database idempotent.
                if version < SCHEMA_VERSION:
                    conn.execute(
                        "UPDATE meta SET value = ? WHERE key = 'schema_version'",
                        (str(SCHEMA_VERSION),),
                    )

    # -- audit ---------------------------------------------------------------

    def audit(
        self,
        entity_type: str,
        entity_id: str,
        action: str,
        *,
        actor: str = "system",
        payload: Optional[Dict[str, Any]] = None,
    ) -> AuditEvent:
        event = AuditEvent(
            event_id=_event_id(),
            entity_type=entity_type,
            entity_id=entity_id,
            action=action,
            actor=actor,
            payload=payload or {},
            created_at=utc_now(),
        )
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO audit(event_id, entity_type, entity_id, action, "
                "actor, payload, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    event.event_id,
                    event.entity_type,
                    event.entity_id,
                    event.action,
                    event.actor,
                    json.dumps(event.payload, ensure_ascii=False),
                    event.created_at.isoformat(),
                ),
            )
        return event

    def list_audit(
        self,
        *,
        entity_type: Optional[str] = None,
        entity_id: Optional[str] = None,
        limit: int = 500,
    ) -> List[AuditEvent]:
        query = "SELECT * FROM audit WHERE 1=1"
        params: List[Any] = []
        if entity_type:
            query += " AND entity_type = ?"
            params.append(entity_type)
        if entity_id:
            query += " AND entity_id = ?"
            params.append(entity_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, limit))
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._audit_from_row(row) for row in rows]

    @staticmethod
    def _audit_from_row(row: sqlite3.Row) -> AuditEvent:
        return AuditEvent(
            event_id=row["event_id"],
            entity_type=row["entity_type"],
            entity_id=row["entity_id"],
            action=row["action"],
            actor=row["actor"],
            payload=json.loads(row["payload"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # -- rules ---------------------------------------------------------------

    def save_rule(self, rule: Rule, *, actor: str = "system", action: str = "save") -> Rule:
        rule.updated_at = utc_now()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO rules(rule_id, payload, status, column_key,
                                  dataset_key, origin, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    payload = excluded.payload,
                    status = excluded.status,
                    column_key = excluded.column_key,
                    dataset_key = excluded.dataset_key,
                    origin = excluded.origin,
                    updated_at = excluded.updated_at
                """,
                (
                    rule.rule_id,
                    _dump(rule),
                    rule.status,
                    normalise_column(rule.column),
                    normalise_dataset(rule.dataset_scope),
                    rule.origin,
                    rule.updated_at.isoformat(),
                ),
            )
        self.audit(
            "rule",
            rule.rule_id,
            action,
            actor=actor,
            payload={"status": rule.status, "column": rule.column},
        )
        return rule

    def get_rule(self, rule_id: str) -> Optional[Rule]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload FROM rules WHERE rule_id = ?", (rule_id,)
            ).fetchone()
        return Rule(**json.loads(row["payload"])) if row else None

    def list_rules(
        self,
        *,
        dataset: Optional[str] = None,
        column: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Rule]:
        query = "SELECT payload FROM rules WHERE 1=1"
        params: List[Any] = []
        if dataset is not None:
            query += " AND dataset_key = ?"
            params.append(normalise_dataset(dataset))
        if column is not None:
            query += " AND column_key = ?"
            params.append(normalise_column(column))
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY rule_id"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [Rule(**json.loads(row["payload"])) for row in rows]

    def update_rule_status(
        self, rule_id: str, status: str, *, actor: str = "reviewer", reason: str = ""
    ) -> Rule:
        rule = self.get_rule(rule_id)
        if rule is None:
            raise KeyError(f"rule not found: {rule_id}")
        rule.status = status  # type: ignore[assignment]
        self.save_rule(rule, actor=actor, action=f"status:{status}")
        return rule

    # -- cases ---------------------------------------------------------------

    def save_case(
        self, case: Case, *, actor: str = "system", action: str = "save"
    ) -> Case:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO cases(case_id, payload, status, column_key,
                                  dataset_key, validation_source,
                                  covered_by_rule, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    payload = excluded.payload,
                    status = excluded.status,
                    column_key = excluded.column_key,
                    dataset_key = excluded.dataset_key,
                    validation_source = excluded.validation_source,
                    covered_by_rule = excluded.covered_by_rule,
                    updated_at = excluded.updated_at
                """,
                (
                    case.case_id,
                    _dump(case),
                    case.status,
                    normalise_column(case.column),
                    normalise_dataset(case.dataset_scope),
                    case.validation_source,
                    case.covered_by_rule,
                    _now_iso(),
                ),
            )
        self.audit(
            "case",
            case.case_id,
            action,
            actor=actor,
            payload={
                "column": case.column,
                "dirty_value": case.dirty_value,
                "corrected_value": case.corrected_value,
                "validation_source": case.validation_source,
            },
        )
        return case

    def get_case(self, case_id: str) -> Optional[Case]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload FROM cases WHERE case_id = ?", (case_id,)
            ).fetchone()
        return Case(**json.loads(row["payload"])) if row else None

    def list_cases(
        self,
        *,
        dataset: Optional[str] = None,
        column: Optional[str] = None,
        status: Optional[str] = None,
        include_covered: bool = True,
        validation_source: Optional[str] = None,
    ) -> List[Case]:
        query = "SELECT payload FROM cases WHERE 1=1"
        params: List[Any] = []
        if dataset is not None:
            query += " AND dataset_key = ?"
            params.append(normalise_dataset(dataset))
        if column is not None:
            query += " AND column_key = ?"
            params.append(normalise_column(column))
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if not include_covered:
            query += " AND covered_by_rule IS NULL"
        if validation_source is not None:
            query += " AND validation_source = ?"
            params.append(validation_source)
        query += " ORDER BY case_id"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [Case(**json.loads(row["payload"])) for row in rows]

    def mark_cases_covered(
        self, case_ids: Iterable[str], rule_id: str, *, actor: str = "system"
    ) -> int:
        ids = list(case_ids)
        covered = 0
        for case_id in ids:
            case = self.get_case(case_id)
            if case is None:
                continue
            case.covered_by_rule = rule_id
            self.save_case(case, actor=actor, action="covered_by_rule")
            covered += 1
        if covered:
            self.audit(
                "rule",
                rule_id,
                "cover_cases",
                actor=actor,
                payload={"case_ids": list(case_ids), "covered": covered},
            )
        return covered

    def unmark_cases_covered(self, rule_id: str, *, actor: str = "system") -> int:
        cases = [case for case in self.list_cases() if case.covered_by_rule == rule_id]
        for case in cases:
            case.covered_by_rule = None
            self.save_case(case, actor=actor, action="uncovered_by_rule")
        if cases:
            self.audit(
                "rule",
                rule_id,
                "uncover_cases",
                actor=actor,
                payload={"case_ids": [case.case_id for case in cases]},
            )
        return len(cases)

    # -- confirmed correct values --------------------------------------------

    def save_confirmed_value(
        self,
        confirmed: ConfirmedValue,
        *,
        actor: str = "system",
        action: str = "save",
    ) -> ConfirmedValue:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO confirmed_values(confirmed_id, payload, status,
                                             column_key, dataset_key, updated_at)
                VALUES(?, ?, ?, ?, ?, ?)
                ON CONFLICT(confirmed_id) DO UPDATE SET
                    payload = excluded.payload,
                    status = excluded.status,
                    column_key = excluded.column_key,
                    dataset_key = excluded.dataset_key,
                    updated_at = excluded.updated_at
                """,
                (
                    confirmed.confirmation_id,
                    _dump(confirmed),
                    "active",
                    normalise_column(confirmed.column),
                    normalise_dataset(confirmed.dataset_scope),
                    _now_iso(),
                ),
            )
        self.audit(
            "confirmed_value",
            confirmed.confirmation_id,
            action,
            actor=actor,
            payload={
                "column": confirmed.column,
                "value": confirmed.value,
                "cell_id": confirmed.cell_id,
            },
        )
        return confirmed

    def get_confirmed_value(self, confirmed_id: str) -> Optional[ConfirmedValue]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload FROM confirmed_values WHERE confirmed_id = ?",
                (confirmed_id,),
            ).fetchone()
        return ConfirmedValue(**json.loads(row["payload"])) if row else None

    def list_confirmed_values(
        self,
        *,
        dataset: Optional[str] = None,
        column: Optional[str] = None,
        status: Optional[str] = "active",
    ) -> List[ConfirmedValue]:
        query = "SELECT payload FROM confirmed_values WHERE 1=1"
        params: List[Any] = []
        if dataset is not None:
            query += " AND dataset_key = ?"
            params.append(normalise_dataset(dataset))
        if column is not None:
            query += " AND column_key = ?"
            params.append(normalise_column(column))
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY confirmed_id"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [ConfirmedValue(**json.loads(row["payload"])) for row in rows]

    # -- candidates ----------------------------------------------------------

    def save_candidate(
        self, candidate: RuleCandidate, *, actor: str = "system", action: str = "save"
    ) -> RuleCandidate:
        candidate.updated_at = utc_now()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO candidates(candidate_id, payload, status,
                                       column_key, dataset_key, updated_at)
                VALUES(?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id) DO UPDATE SET
                    payload = excluded.payload,
                    status = excluded.status,
                    column_key = excluded.column_key,
                    dataset_key = excluded.dataset_key,
                    updated_at = excluded.updated_at
                """,
                (
                    candidate.candidate_id,
                    _dump(candidate),
                    candidate.status,
                    normalise_column(candidate.proposed_rule.column),
                    normalise_dataset(candidate.proposed_rule.dataset_scope),
                    candidate.updated_at.isoformat(),
                ),
            )
        self.audit(
            "candidate",
            candidate.candidate_id,
            action,
            actor=actor,
            payload={"status": candidate.status},
        )
        return candidate

    def get_candidate(self, candidate_id: str) -> Optional[RuleCandidate]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload FROM candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return RuleCandidate(**json.loads(row["payload"])) if row else None

    def list_candidates(
        self,
        *,
        status: Optional[str] = None,
        dataset: Optional[str] = None,
        column: Optional[str] = None,
    ) -> List[RuleCandidate]:
        query = "SELECT payload FROM candidates WHERE 1=1"
        params: List[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if dataset is not None:
            query += " AND dataset_key = ?"
            params.append(normalise_dataset(dataset))
        if column is not None:
            query += " AND column_key = ?"
            params.append(normalise_column(column))
        query += " ORDER BY candidate_id"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [RuleCandidate(**json.loads(row["payload"])) for row in rows]

    # -- reviews -------------------------------------------------------------

    def save_review(
        self, review: ReviewDecision, *, actor: str = "system"
    ) -> ReviewDecision:
        review.updated_at = utc_now()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO reviews(decision_id, payload, status, run_id,
                                    cell_id, column_key, dataset_key, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(decision_id) DO UPDATE SET
                    payload = excluded.payload,
                    status = excluded.status,
                    run_id = excluded.run_id,
                    cell_id = excluded.cell_id,
                    column_key = excluded.column_key,
                    dataset_key = excluded.dataset_key,
                    updated_at = excluded.updated_at
                """,
                (
                    review.decision_id,
                    _dump(review),
                    review.status,
                    review.run_id,
                    review.cell_id,
                    normalise_column(review.column),
                    normalise_dataset(review.dataset),
                    review.updated_at.isoformat(),
                ),
            )
        self.audit(
            "review",
            review.decision_id,
            f"status:{review.status}",
            actor=actor,
            payload={"cell_id": review.cell_id, "run_id": review.run_id},
        )
        return review

    def get_review(self, decision_id: str) -> Optional[ReviewDecision]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload FROM reviews WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
        return ReviewDecision(**json.loads(row["payload"])) if row else None

    def find_pending_review(
        self, run_id: Optional[str], cell_id: str
    ) -> Optional[ReviewDecision]:
        query = "SELECT payload FROM reviews WHERE cell_id = ? AND status = 'pending'"
        params: List[Any] = [cell_id]
        if run_id is not None:
            query += " AND run_id = ?"
            params.append(run_id)
        query += " ORDER BY updated_at DESC LIMIT 1"
        with self._connection() as conn:
            row = conn.execute(query, params).fetchone()
        return ReviewDecision(**json.loads(row["payload"])) if row else None

    def list_reviews(
        self,
        *,
        status: Optional[str] = None,
        dataset: Optional[str] = None,
        column: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 500,
    ) -> List[ReviewDecision]:
        query = "SELECT payload FROM reviews WHERE 1=1"
        params: List[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if dataset is not None:
            query += " AND dataset_key = ?"
            params.append(normalise_dataset(dataset))
        if column is not None:
            query += " AND column_key = ?"
            params.append(normalise_column(column))
        if run_id is not None:
            query += " AND run_id = ?"
            params.append(run_id)
        query += " ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, limit))
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [ReviewDecision(**json.loads(row["payload"])) for row in rows]

    # -- stats ---------------------------------------------------------------

    def clear_knowledge(
        self,
        *,
        dataset: Optional[str] = None,
        rules: bool = True,
        cases: bool = True,
        candidates: bool = False,
        confirmed_values: bool = False,
        reviews: bool = False,
        actor: str = "system",
    ) -> Dict[str, int]:
        """Delete stored knowledge rows and return per-table counts.

        The bundled JSONL files, imported source files and the append-only
        audit history are not touched. ``dataset`` limits the deletion to one
        dataset; ``None`` clears every dataset.
        """

        selected = {
            "rules": rules,
            "cases": cases,
            "candidates": candidates,
            "confirmed_values": confirmed_values,
            "reviews": reviews,
        }
        if not any(selected.values()):
            raise ValueError("at least one store table must be selected")
        dataset_key = (
            normalise_dataset(dataset)
            if dataset is not None and str(dataset).strip()
            else None
        )
        deleted: Dict[str, int] = {}
        with self._connection() as conn:
            for table, enabled in selected.items():
                if not enabled:
                    deleted[table] = 0
                    continue
                if dataset_key is None:
                    cursor = conn.execute(f"DELETE FROM {table}")
                else:
                    cursor = conn.execute(
                        f"DELETE FROM {table} WHERE dataset_key = ?",
                        (dataset_key,),
                    )
                deleted[table] = max(0, int(cursor.rowcount or 0))
        self.audit(
            "store",
            dataset_key or "*",
            "clear_knowledge",
            actor=actor,
            payload={"dataset": dataset_key, **deleted},
        )
        return deleted

    def stats(self) -> StoreStats:
        with self._connection() as conn:
            def count(sql: str, params: tuple = ()) -> int:
                return int(conn.execute(sql, params).fetchone()[0])

            return StoreStats(
                rules_total=count("SELECT COUNT(*) FROM rules"),
                rules_active=count(
                    "SELECT COUNT(*) FROM rules WHERE status = 'active'"
                ),
                rules_disabled=count(
                    "SELECT COUNT(*) FROM rules WHERE status = 'disabled'"
                ),
                rules_revoked=count(
                    "SELECT COUNT(*) FROM rules WHERE status = 'revoked'"
                ),
                cases_total=count("SELECT COUNT(*) FROM cases"),
                cases_active=count(
                    "SELECT COUNT(*) FROM cases WHERE status = 'active'"
                ),
                cases_covered=count(
                    "SELECT COUNT(*) FROM cases WHERE covered_by_rule IS NOT NULL"
                ),
                confirmed_values=count("SELECT COUNT(*) FROM confirmed_values"),
                candidates_total=count("SELECT COUNT(*) FROM candidates"),
                candidates_pending=count(
                    "SELECT COUNT(*) FROM candidates WHERE status IN "
                    "('candidate', 'unverified', 'approved')"
                ),
                candidates_promoted=count(
                    "SELECT COUNT(*) FROM candidates WHERE status = 'promoted'"
                ),
                reviews_pending=count(
                    "SELECT COUNT(*) FROM reviews WHERE status = 'pending'"
                ),
                reviews_total=count("SELECT COUNT(*) FROM reviews"),
                audit_events=count("SELECT COUNT(*) FROM audit"),
            )

    def close(self) -> None:
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None


__all__ = ["ResearchStore", "SCHEMA_VERSION"]
