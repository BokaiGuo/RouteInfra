# SPDX-License-Identifier: Apache-2.0
"""Append-only SQLite persistence for reproducible optimization trials."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from .archive import Candidate
from .search import Evaluation


class SQLiteResearchStore:
    """Durably store run metadata and content-bound evaluation receipts.

    Raw prompts and source contents are intentionally excluded. Candidate
    source trees are persisted separately by the agent's artifact store.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    manifest_digest TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluations (
                    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
                    sequence INTEGER NOT NULL,
                    receipt_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    artifact_digest TEXT NOT NULL,
                    parent_id TEXT,
                    diagnosis_json TEXT,
                    evidence_json TEXT NOT NULL,
                    diagnostic_card_json TEXT NOT NULL,
                    stages_json TEXT NOT NULL,
                    retained INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, sequence),
                    UNIQUE (experiment_id, receipt_id),
                    UNIQUE (experiment_id, candidate_id)
                );
                CREATE TABLE IF NOT EXISTS events (
                    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
                    sequence INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, sequence)
                );
                CREATE TRIGGER IF NOT EXISTS evaluations_no_update
                BEFORE UPDATE ON evaluations
                BEGIN
                    SELECT RAISE(ABORT, 'evaluation receipts are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS evaluations_no_delete
                BEFORE DELETE ON evaluations
                BEGIN
                    SELECT RAISE(ABORT, 'evaluation receipts are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS experiments_no_update
                BEFORE UPDATE ON experiments
                BEGIN
                    SELECT RAISE(ABORT, 'experiment records are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS experiments_no_delete
                BEFORE DELETE ON experiments
                BEGIN
                    SELECT RAISE(ABORT, 'experiment records are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS events_no_update
                BEFORE UPDATE ON events
                BEGIN
                    SELECT RAISE(ABORT, 'experiment events are immutable');
                END;
                CREATE TRIGGER IF NOT EXISTS events_no_delete
                BEFORE DELETE ON events
                BEGIN
                    SELECT RAISE(ABORT, 'experiment events are immutable');
                END;
                """
            )

    def create_experiment(self, experiment_id: str, *, manifest_digest: str) -> None:
        if not experiment_id or not manifest_digest:
            raise ValueError("experiment_id and manifest_digest are required")
        try:
            with self._connection() as connection:
                connection.execute(
                    "INSERT INTO experiments VALUES (?, ?, ?)",
                    (experiment_id, manifest_digest, _now()),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"experiment already exists: {experiment_id}") from exc

    def append_evaluation(
        self,
        experiment_id: str,
        candidate: Candidate,
        evaluation: Evaluation,
        *,
        diagnosis: Mapping[str, Any] | None = None,
        retained: bool = False,
    ) -> int:
        evidence = evaluation.evidence
        stages = [
            {
                "stage": item.stage.value,
                "status": item.status.value,
                "duration_ms": item.duration_ms,
                "artifact_digest": item.artifact_digest,
                "proof_scope_digest": item.proof_scope_digest,
                "counterexample_digest": item.counterexample_digest,
                "failure_digest": item.failure_digest,
                "speedup": item.speedup,
                "metrics": dict(item.metrics),
                "detail": item.detail,
            }
            for item in evaluation.stage_results
        ]
        values = (
            experiment_id,
            evidence.receipt_id,
            candidate.candidate_id,
            candidate.artifact_digest,
            candidate.parent_id,
            _json(dict(diagnosis)) if diagnosis is not None else None,
            _json(
                {
                    "lane": evidence.lane.value,
                    "symbolic_status": evidence.symbolic_status.value,
                    "correctness_passed": evidence.correctness_passed,
                    "measurement_valid": evidence.measurement_valid,
                    "speedup": evidence.speedup,
                    "receipt_id": evidence.receipt_id,
                    "proof_scope_digest": evidence.proof_scope_digest,
                    "counterexample_digest": evidence.counterexample_digest,
                    "failure_digest": evidence.failure_digest,
                }
            ),
            _json(evaluation.diagnostic_card),
            _json(stages),
            int(retained),
            _now(),
        )
        try:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                sequence = connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) + 1 FROM evaluations "
                    "WHERE experiment_id = ?",
                    (experiment_id,),
                ).fetchone()[0]
                connection.execute(
                    """
                    INSERT INTO evaluations (
                        experiment_id, sequence, receipt_id, candidate_id,
                        artifact_digest, parent_id, diagnosis_json, evidence_json,
                        diagnostic_card_json, stages_json, retained, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (experiment_id, sequence, *values[1:]),
                )
                return int(sequence)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"duplicate or unknown evaluation receipt: {exc}") from exc

    def list_evaluations(self, experiment_id: str) -> tuple[dict[str, Any], ...]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT sequence, receipt_id, candidate_id, artifact_digest,
                       parent_id, diagnosis_json, evidence_json,
                       diagnostic_card_json, stages_json, retained, created_at
                FROM evaluations WHERE experiment_id = ? ORDER BY sequence
                """,
                (experiment_id,),
            ).fetchall()
        return tuple(
            {
                "sequence": row[0],
                "receipt_id": row[1],
                "candidate_id": row[2],
                "artifact_digest": row[3],
                "parent_id": row[4],
                "diagnosis": json.loads(row[5]) if row[5] is not None else None,
                "evidence": json.loads(row[6]),
                "diagnostic_card": json.loads(row[7]),
                "stages": json.loads(row[8]),
                "retained": bool(row[9]),
                "created_at": row[10],
            }
            for row in rows
        )

    def append_event(
        self, experiment_id: str, event_type: str, payload: Mapping[str, Any]
    ) -> int:
        if not event_type:
            raise ValueError("event_type is required")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            sequence = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 FROM events "
                "WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                (experiment_id, sequence, event_type, _json(dict(payload)), _now()),
            )
            return int(sequence)

    def list_events(self, experiment_id: str) -> tuple[dict[str, Any], ...]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT sequence, event_type, payload_json, created_at FROM events "
                "WHERE experiment_id = ? ORDER BY sequence",
                (experiment_id,),
            ).fetchall()
        return tuple(
            {
                "sequence": row[0],
                "event_type": row[1],
                "payload": json.loads(row[2]),
                "created_at": row[3],
            }
            for row in rows
        )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = FULL")
        try:
            with connection:
                yield connection
        finally:
            connection.close()


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
