# SPDX-License-Identifier: Apache-2.0
"""Durable control-plane state repositories."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any, Optional

from routeinfra.contracts import (
    CapabilityReceipt,
    CapabilityState,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
    QualityReceipt,
    RouteReceipt,
)


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _model_from_dict(payload: dict) -> ModelVariant:
    payload = dict(payload)
    payload.pop("identity", None)
    return ModelVariant(**payload)


def _profile_from_dict(payload: dict) -> ExecutionProfile:
    payload = dict(payload)
    payload["operator_set"] = tuple(payload.get("operator_set") or ())
    return ExecutionProfile(**payload)


def _capability_from_dict(payload: dict) -> CapabilityReceipt:
    return CapabilityReceipt(
        receipt_id=payload["receipt_id"],
        node_id=payload["node_id"],
        state=CapabilityState(payload["state"]),
        runtime_version=payload["runtime_version"],
        runtime_fingerprint=payload["runtime_fingerprint"],
        device_fingerprint=payload["device_fingerprint"],
        model=_model_from_dict(payload["model"]) if payload.get("model") else None,
        profile=_profile_from_dict(payload["profile"]) if payload.get("profile") else None,
        issued_at=_parse_time(payload["issued_at"]),
        expires_at=_parse_time(payload["expires_at"]),
        checks=dict(payload.get("checks") or {}),
        metrics=dict(payload.get("metrics") or {}),
        failure_code=FailureCode(payload["failure_code"]) if payload.get("failure_code") else None,
        failure_detail=str(payload.get("failure_detail") or ""),
        evidence_kind=str(payload.get("evidence_kind") or "execution"),
    )


class SQLiteStateStore:
    """SQLite repository for standalone agents and development controllers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS model_variants (
                variant_id TEXT PRIMARY KEY,
                model_group TEXT NOT NULL,
                identity TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS capability_receipts (
                receipt_id TEXT PRIMARY KEY,
                node_id TEXT NOT NULL,
                model_variant_id TEXT,
                profile_id TEXT,
                expires_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_capability_node ON capability_receipts(node_id);
            CREATE TABLE IF NOT EXISTS quality_receipts (
                receipt_id TEXT PRIMARY KEY,
                model_variant_id TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS route_receipts (
                receipt_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def register_model(self, model: ModelVariant) -> None:
        payload = json.dumps(model.to_dict(), sort_keys=True)
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO model_variants(variant_id, model_group, identity, payload_json)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(variant_id) DO UPDATE SET
                     model_group=excluded.model_group,
                     identity=excluded.identity,
                     payload_json=excluded.payload_json""",
                (model.variant_id, model.model_group, model.identity, payload),
            )

    def get_model(self, variant_id: str) -> Optional[ModelVariant]:
        with self._lock:
            row = self._connection.execute(
                "SELECT payload_json FROM model_variants WHERE variant_id = ?", (variant_id,)
            ).fetchone()
        return _model_from_dict(json.loads(row[0])) if row else None

    def list_models(self, model_group: Optional[str] = None) -> list[ModelVariant]:
        query = "SELECT payload_json FROM model_variants"
        args: tuple[str, ...] = ()
        if model_group is not None:
            query += " WHERE model_group = ?"
            args = (model_group,)
        query += " ORDER BY variant_id"
        with self._lock:
            rows = self._connection.execute(query, args).fetchall()
        return [_model_from_dict(json.loads(row[0])) for row in rows]

    def put_capability(self, receipt: CapabilityReceipt) -> None:
        payload = json.dumps(receipt.to_dict(), sort_keys=True)
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT OR REPLACE INTO capability_receipts
                   (receipt_id, node_id, model_variant_id, profile_id, expires_at, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    receipt.receipt_id,
                    receipt.node_id,
                    receipt.model.variant_id if receipt.model else None,
                    receipt.profile.profile_id if receipt.profile else None,
                    receipt.to_dict()["expires_at"],
                    payload,
                ),
            )

    def list_capabilities(
        self,
        *,
        node_id: Optional[str] = None,
        model_variant_id: Optional[str] = None,
    ) -> list[CapabilityReceipt]:
        clauses: list[str] = []
        args: list[str] = []
        if node_id is not None:
            clauses.append("node_id = ?")
            args.append(node_id)
        if model_variant_id is not None:
            clauses.append("model_variant_id = ?")
            args.append(model_variant_id)
        query = "SELECT payload_json FROM capability_receipts"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY receipt_id"
        with self._lock:
            rows = self._connection.execute(query, tuple(args)).fetchall()
        return [_capability_from_dict(json.loads(row[0])) for row in rows]

    def put_quality(self, receipt: QualityReceipt) -> None:
        payload = json.dumps(receipt.to_dict(), sort_keys=True)
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO quality_receipts VALUES (?, ?, ?, ?)",
                (receipt.receipt_id, receipt.model_variant_id, receipt.to_dict()["expires_at"], payload),
            )

    def list_quality(self, model_variant_id: str) -> list[QualityReceipt]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT payload_json FROM quality_receipts WHERE model_variant_id = ? ORDER BY receipt_id",
                (model_variant_id,),
            ).fetchall()
        receipts: list[QualityReceipt] = []
        for row in rows:
            payload = json.loads(row[0])
            receipts.append(
                QualityReceipt(
                    receipt_id=payload["receipt_id"],
                    model_variant_id=payload["model_variant_id"],
                    benchmark=payload["benchmark"],
                    score=float(payload["score"]),
                    metric=payload["metric"],
                    dataset_digest=payload["dataset_digest"],
                    issued_at=_parse_time(payload["issued_at"]),
                    expires_at=_parse_time(payload["expires_at"]),
                    sample_count=int(payload["sample_count"]),
                )
            )
        return receipts

    def put_route_receipt(self, receipt: RouteReceipt) -> None:
        payload = receipt.to_dict()
        request_id = str(payload.get("request", {}).get("request_id") or "")
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO route_receipts VALUES (?, ?, ?, ?)",
                (receipt.receipt_id, request_id, payload["created_at"], json.dumps(payload, sort_keys=True)),
            )


def _decoded_json(value: Any) -> dict:
    return dict(value) if isinstance(value, dict) else json.loads(value)


class PostgresStateStore:
    """PostgreSQL repository for clustered controllers.

    Import and connection are lazy so standalone installations remain zero-config.
    """

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("PostgreSQL storage requires routeinfra[postgres]") from exc
        self._connection = psycopg.connect(dsn, autocommit=True)
        with self._connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS model_variants (
                    variant_id TEXT PRIMARY KEY,
                    model_group TEXT NOT NULL,
                    identity TEXT NOT NULL,
                    payload_json JSONB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS capability_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    model_variant_id TEXT,
                    profile_id TEXT,
                    expires_at TIMESTAMPTZ NOT NULL,
                    payload_json JSONB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_capability_node ON capability_receipts(node_id);
                CREATE TABLE IF NOT EXISTS quality_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    model_variant_id TEXT NOT NULL,
                    expires_at TIMESTAMPTZ NOT NULL,
                    payload_json JSONB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS route_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    payload_json JSONB NOT NULL
                )
                """
            )

    def close(self) -> None:
        self._connection.close()

    def register_model(self, model: ModelVariant) -> None:
        with self._connection.cursor() as cursor:
            cursor.execute(
                """INSERT INTO model_variants VALUES (%s, %s, %s, %s::jsonb)
                   ON CONFLICT(variant_id) DO UPDATE SET
                     model_group=excluded.model_group,
                     identity=excluded.identity,
                     payload_json=excluded.payload_json""",
                (model.variant_id, model.model_group, model.identity, json.dumps(model.to_dict())),
            )

    def get_model(self, variant_id: str) -> Optional[ModelVariant]:
        with self._connection.cursor() as cursor:
            cursor.execute("SELECT payload_json FROM model_variants WHERE variant_id = %s", (variant_id,))
            row = cursor.fetchone()
        return _model_from_dict(_decoded_json(row[0])) if row else None

    def list_models(self, model_group: Optional[str] = None) -> list[ModelVariant]:
        with self._connection.cursor() as cursor:
            if model_group is None:
                cursor.execute("SELECT payload_json FROM model_variants ORDER BY variant_id")
            else:
                cursor.execute(
                    "SELECT payload_json FROM model_variants WHERE model_group = %s ORDER BY variant_id",
                    (model_group,),
                )
            rows = cursor.fetchall()
        return [_model_from_dict(_decoded_json(row[0])) for row in rows]

    def put_capability(self, receipt: CapabilityReceipt) -> None:
        payload = receipt.to_dict()
        with self._connection.cursor() as cursor:
            cursor.execute(
                """INSERT INTO capability_receipts VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                   ON CONFLICT(receipt_id) DO UPDATE SET payload_json=excluded.payload_json,
                     expires_at=excluded.expires_at""",
                (
                    receipt.receipt_id,
                    receipt.node_id,
                    receipt.model.variant_id if receipt.model else None,
                    receipt.profile.profile_id if receipt.profile else None,
                    receipt.expires_at,
                    json.dumps(payload),
                ),
            )

    def list_capabilities(
        self,
        *,
        node_id: Optional[str] = None,
        model_variant_id: Optional[str] = None,
    ) -> list[CapabilityReceipt]:
        clauses: list[str] = []
        args: list[str] = []
        if node_id is not None:
            clauses.append("node_id = %s")
            args.append(node_id)
        if model_variant_id is not None:
            clauses.append("model_variant_id = %s")
            args.append(model_variant_id)
        query = "SELECT payload_json FROM capability_receipts"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY receipt_id"
        with self._connection.cursor() as cursor:
            cursor.execute(query, tuple(args))
            rows = cursor.fetchall()
        return [_capability_from_dict(_decoded_json(row[0])) for row in rows]

    def put_quality(self, receipt: QualityReceipt) -> None:
        with self._connection.cursor() as cursor:
            cursor.execute(
                """INSERT INTO quality_receipts VALUES (%s, %s, %s, %s::jsonb)
                   ON CONFLICT(receipt_id) DO UPDATE SET payload_json=excluded.payload_json,
                     expires_at=excluded.expires_at""",
                (
                    receipt.receipt_id,
                    receipt.model_variant_id,
                    receipt.expires_at,
                    json.dumps(receipt.to_dict()),
                ),
            )

    def put_route_receipt(self, receipt: RouteReceipt) -> None:
        payload = receipt.to_dict()
        request_id = str(payload.get("request", {}).get("request_id") or "")
        with self._connection.cursor() as cursor:
            cursor.execute(
                """INSERT INTO route_receipts VALUES (%s, %s, %s, %s::jsonb)
                   ON CONFLICT(receipt_id) DO UPDATE SET payload_json=excluded.payload_json""",
                (receipt.receipt_id, request_id, receipt.created_at, json.dumps(payload)),
            )


def open_state_store(location: str | Path):
    value = str(location)
    if value.startswith(("postgresql://", "postgres://")):
        return PostgresStateStore(value)
    return SQLiteStateStore(value)
