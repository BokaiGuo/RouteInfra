# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from routeinfra.research.performance_evolution import (
    AssuranceLane,
    Candidate,
    Evidence,
    Evaluation,
    SQLiteResearchStore,
    SymbolicStatus,
)


def _evaluation():
    return Evaluation(
        evidence=Evidence(
            lane=AssuranceLane.EMPIRICAL,
            symbolic_status=SymbolicStatus.NOT_APPLICABLE,
            correctness_passed=True,
            measurement_valid=True,
            speedup=1.25,
            receipt_id="routeinfra-evaluation:sha256:abc",
        ),
        diagnostic_card={"speedup": 1.25, "stages": []},
    )


def test_sqlite_store_persists_append_only_evaluation_receipts(tmp_path: Path):
    database = tmp_path / "receipts.sqlite3"
    candidate = Candidate("candidate-1", "sha256:source", (1, 2), parent_id="seed")
    store = SQLiteResearchStore(database)
    store.create_experiment("run-1", manifest_digest="sha256:manifest")
    store.append_evaluation(
        "run-1",
        candidate,
        _evaluation(),
        diagnosis={"bottleneck": "memory", "hypothesis": "reuse tiles"},
        retained=True,
    )

    reopened = SQLiteResearchStore(database)
    rows = reopened.list_evaluations("run-1")

    assert len(rows) == 1
    assert rows[0]["candidate_id"] == "candidate-1"
    assert rows[0]["artifact_digest"] == "sha256:source"
    assert rows[0]["diagnosis"]["hypothesis"] == "reuse tiles"
    assert rows[0]["evidence"]["receipt_id"] == "routeinfra-evaluation:sha256:abc"
    assert rows[0]["retained"] is True
    with pytest.raises(ValueError, match="already exists"):
        reopened.create_experiment("run-1", manifest_digest="sha256:manifest")


def test_sqlite_store_rejects_receipt_id_reuse(tmp_path: Path):
    store = SQLiteResearchStore(tmp_path / "receipts.sqlite3")
    store.create_experiment("run", manifest_digest="sha256:manifest")
    evaluation = _evaluation()
    store.append_evaluation("run", Candidate("one", "sha256:one", (0,)), evaluation)

    with pytest.raises(ValueError, match="receipt"):
        store.append_evaluation(
            "run",
            Candidate("two", "sha256:two", (1,)),
            evaluation,
        )


def test_sqlite_receipts_cannot_be_updated_or_deleted(tmp_path: Path):
    database = tmp_path / "receipts.sqlite3"
    store = SQLiteResearchStore(database)
    store.create_experiment("run", manifest_digest="sha256:manifest")
    store.append_evaluation("run", Candidate("one", "sha256:one", (0,)), _evaluation())

    with sqlite3.connect(database) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute(
                "UPDATE evaluations SET retained = 1 WHERE candidate_id = 'one'"
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("DELETE FROM evaluations WHERE candidate_id = 'one'")


def test_sqlite_store_preserves_redacted_failure_events(tmp_path: Path):
    store = SQLiteResearchStore(tmp_path / "receipts.sqlite3")
    store.create_experiment("run", manifest_digest="sha256:manifest")

    store.append_event(
        "run",
        "proposal_failed",
        {"error_type": "ValueError", "error_digest": "sha256:failure"},
    )

    event = store.list_events("run")[0]
    assert event["event_type"] == "proposal_failed"
    assert event["payload"] == {
        "error_type": "ValueError",
        "error_digest": "sha256:failure",
    }
