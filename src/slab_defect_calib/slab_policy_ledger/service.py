"""SQLite WAL ledger for grade calibration policy versions, feedback, and decision snapshots."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from .contracts import (
    DecisionSnapshotRecord,
    GradePolicyVersion,
    LabFeedbackRecord,
    OptimisticLockConflictError,
    PolicyNotFoundError,
    PolicyPublishRequest,
    PolicyStatus,
)


class SlabPolicyLedger:
    """Persistent WAL store coordinating policy epochs, canary rollouts, and idempotent rulings."""

    def __init__(self, db_path: str | Path, busy_timeout_ms: int = 5000) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._lock = threading.RLock()
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=self._busy_timeout_ms / 1000.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS epoch_counter (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_epoch INTEGER NOT NULL
                );
                INSERT OR IGNORE INTO epoch_counter (id, current_epoch) VALUES (1, 0);

                CREATE TABLE IF NOT EXISTS grade_policies (
                    grade_code TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    policy_epoch INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    slope REAL NOT NULL,
                    intercept REAL NOT NULL,
                    spot_threshold REAL NOT NULL,
                    full_threshold REAL NOT NULL,
                    scrap_threshold REAL NOT NULL,
                    feature_scales_json TEXT NOT NULL,
                    feature_offsets_json TEXT NOT NULL,
                    canary_ratio REAL NOT NULL,
                    created_ts REAL NOT NULL,
                    note TEXT NOT NULL,
                    PRIMARY KEY (grade_code, version)
                );

                CREATE INDEX IF NOT EXISTS idx_grade_policies_status
                    ON grade_policies (grade_code, status, version);

                CREATE TABLE IF NOT EXISTS decision_snapshots (
                    idempotency_key TEXT PRIMARY KEY,
                    slab_id TEXT NOT NULL,
                    heat_id TEXT NOT NULL,
                    grade_code TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    policy_epoch INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    calibrated_prob REAL NOT NULL,
                    is_ood INTEGER NOT NULL,
                    drift_level TEXT NOT NULL,
                    expected_cost REAL NOT NULL,
                    payload_digest TEXT NOT NULL,
                    recorded_ts REAL NOT NULL,
                    details_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_decision_snapshots_grade
                    ON decision_snapshots (grade_code, recorded_ts DESC);

                CREATE INDEX IF NOT EXISTS idx_decision_snapshots_slab
                    ON decision_snapshots (slab_id, policy_epoch DESC);

                CREATE TABLE IF NOT EXISTS lab_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    slab_id TEXT NOT NULL,
                    grade_code TEXT NOT NULL,
                    confirmed_defect INTEGER NOT NULL,
                    event_ts REAL NOT NULL,
                    arrival_ts REAL NOT NULL,
                    retracted_at REAL,
                    source_note TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_lab_feedback_grade
                    ON lab_feedback (grade_code, event_ts);

                CREATE TABLE IF NOT EXISTS policy_audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    grade_code TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    from_version INTEGER,
                    to_version INTEGER NOT NULL,
                    policy_epoch INTEGER NOT NULL,
                    event_ts REAL NOT NULL,
                    reason TEXT NOT NULL
                );
                """
            )

    def _next_epoch(self, conn: sqlite3.Connection) -> int:
        conn.execute("UPDATE epoch_counter SET current_epoch = current_epoch + 1 WHERE id = 1")
        row = conn.execute("SELECT current_epoch FROM epoch_counter WHERE id = 1").fetchone()
        return int(row["current_epoch"])

    def _row_to_policy(self, row: sqlite3.Row) -> GradePolicyVersion:
        return GradePolicyVersion(
            grade_code=str(row["grade_code"]),
            version=int(row["version"]),
            policy_epoch=int(row["policy_epoch"]),
            status=PolicyStatus(str(row["status"])),
            temperature=float(row["temperature"]),
            slope=float(row["slope"]),
            intercept=float(row["intercept"]),
            spot_threshold=float(row["spot_threshold"]),
            full_threshold=float(row["full_threshold"]),
            scrap_threshold=float(row["scrap_threshold"]),
            feature_scales={str(k): float(v) for k, v in json.loads(row["feature_scales_json"]).items()},
            feature_offsets={str(k): float(v) for k, v in json.loads(row["feature_offsets_json"]).items()},
            canary_ratio=float(row["canary_ratio"]),
            created_ts=float(row["created_ts"]),
            note=str(row["note"]),
        )

    def _row_to_snapshot(self, row: sqlite3.Row) -> DecisionSnapshotRecord:
        return DecisionSnapshotRecord(
            idempotency_key=str(row["idempotency_key"]),
            slab_id=str(row["slab_id"]),
            heat_id=str(row["heat_id"]),
            grade_code=str(row["grade_code"]),
            policy_version=int(row["policy_version"]),
            policy_epoch=int(row["policy_epoch"]),
            action=str(row["action"]),
            calibrated_prob=float(row["calibrated_prob"]),
            is_ood=bool(row["is_ood"]),
            drift_level=str(row["drift_level"]),
            expected_cost=float(row["expected_cost"]),
            payload_digest=str(row["payload_digest"]),
            recorded_ts=float(row["recorded_ts"]),
            details=json.loads(row["details_json"]),
        )

    def _row_to_feedback(self, row: sqlite3.Row) -> LabFeedbackRecord:
        return LabFeedbackRecord(
            feedback_id=str(row["feedback_id"]),
            slab_id=str(row["slab_id"]),
            grade_code=str(row["grade_code"]),
            confirmed_defect=bool(row["confirmed_defect"]),
            event_ts=float(row["event_ts"]),
            arrival_ts=float(row["arrival_ts"]),
            retracted_at=None if row["retracted_at"] is None else float(row["retracted_at"]),
            source_note=str(row["source_note"]),
        )

    def bootstrap_defaults(self, default_grades: dict[str, dict[str, Any]]) -> list[GradePolicyVersion]:
        seeded: list[GradePolicyVersion] = []
        with self._lock:
            for grade_code, spec in sorted(default_grades.items()):
                if self.get_latest_version(grade_code) == 0:
                    req = PolicyPublishRequest(
                        grade_code=grade_code,
                        expected_version=0,
                        temperature=float(spec["temperature"]),
                        slope=float(spec["slope"]),
                        intercept=float(spec["intercept"]),
                        spot_threshold=float(spec["spot_threshold"]),
                        full_threshold=float(spec["full_threshold"]),
                        scrap_threshold=float(spec["scrap_threshold"]),
                        feature_scales={str(k): float(v) for k, v in spec.get("feature_scales", {}).items()},
                        feature_offsets={str(k): float(v) for k, v in spec.get("feature_offsets", {}).items()},
                        canary_ratio=0.0,
                        activate_immediately=True,
                        note="initial baseline",
                    )
                    seeded.append(self.publish_policy(req))
        return seeded

    def get_latest_version(self, grade_code: str) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM grade_policies WHERE grade_code = ?",
                (grade_code,),
            ).fetchone()
            return int(row["max_ver"])

    def get_current_epoch(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT current_epoch FROM epoch_counter WHERE id = 1").fetchone()
            return int(row["current_epoch"])

    def publish_policy(self, req: PolicyPublishRequest) -> GradePolicyVersion:
        req.validate()
        now_ts = time.time()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM grade_policies WHERE grade_code = ?",
                (req.grade_code,),
            ).fetchone()
            current_latest = int(row["max_ver"])
            if current_latest != req.expected_version:
                raise OptimisticLockConflictError(
                    f"grade {req.grade_code} expected version {req.expected_version}, "
                    f"but current latest is {current_latest}"
                )
            new_version = current_latest + 1
            new_epoch = self._next_epoch(conn)
            if req.activate_immediately or current_latest == 0:
                status = PolicyStatus.ACTIVE
                canary_ratio = 0.0
                conn.execute(
                    "UPDATE grade_policies SET status = ? WHERE grade_code = ? AND status IN (?, ?)",
                    (PolicyStatus.ARCHIVED.value, req.grade_code, PolicyStatus.ACTIVE.value, PolicyStatus.CANARY.value),
                )
            else:
                status = PolicyStatus.CANARY
                canary_ratio = req.canary_ratio if req.canary_ratio > 0.0 else 0.2
                conn.execute(
                    "UPDATE grade_policies SET status = ? WHERE grade_code = ? AND status = ?",
                    (PolicyStatus.ARCHIVED.value, req.grade_code, PolicyStatus.CANARY.value),
                )
            conn.execute(
                """
                INSERT INTO grade_policies (
                    grade_code, version, policy_epoch, status, temperature, slope, intercept,
                    spot_threshold, full_threshold, scrap_threshold,
                    feature_scales_json, feature_offsets_json, canary_ratio, created_ts, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    req.grade_code,
                    new_version,
                    new_epoch,
                    status.value,
                    req.temperature,
                    req.slope,
                    req.intercept,
                    req.spot_threshold,
                    req.full_threshold,
                    req.scrap_threshold,
                    json.dumps(dict(sorted(req.feature_scales.items())), sort_keys=True),
                    json.dumps(dict(sorted(req.feature_offsets.items())), sort_keys=True),
                    canary_ratio,
                    now_ts,
                    req.note,
                ),
            )
            conn.execute(
                """
                INSERT INTO policy_audit_log (
                    grade_code, event_type, from_version, to_version, policy_epoch, event_ts, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    req.grade_code,
                    "PUBLISH_" + status.value,
                    current_latest if current_latest > 0 else None,
                    new_version,
                    new_epoch,
                    now_ts,
                    req.note or "policy publish",
                ),
            )
            inserted = conn.execute(
                "SELECT * FROM grade_policies WHERE grade_code = ? AND version = ?",
                (req.grade_code, new_version),
            ).fetchone()
            return self._row_to_policy(inserted)

    def promote_canary(self, grade_code: str, version: int) -> GradePolicyVersion:
        now_ts = time.time()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            target = conn.execute(
                "SELECT * FROM grade_policies WHERE grade_code = ? AND version = ?",
                (grade_code, version),
            ).fetchone()
            if target is None or target["status"] != PolicyStatus.CANARY.value:
                raise PolicyNotFoundError(f"no canary policy v{version} for grade {grade_code}")
            active = conn.execute(
                "SELECT version FROM grade_policies WHERE grade_code = ? AND status = ?",
                (grade_code, PolicyStatus.ACTIVE.value),
            ).fetchone()
            prev_ver = int(active["version"]) if active else None
            new_epoch = self._next_epoch(conn)
            conn.execute(
                "UPDATE grade_policies SET status = ? WHERE grade_code = ? AND status = ?",
                (PolicyStatus.ARCHIVED.value, grade_code, PolicyStatus.ACTIVE.value),
            )
            conn.execute(
                """
                UPDATE grade_policies
                SET status = ?, policy_epoch = ?, canary_ratio = 0.0
                WHERE grade_code = ? AND version = ?
                """,
                (PolicyStatus.ACTIVE.value, new_epoch, grade_code, version),
            )
            conn.execute(
                """
                INSERT INTO policy_audit_log (
                    grade_code, event_type, from_version, to_version, policy_epoch, event_ts, reason
                ) VALUES (?, 'PROMOTE_CANARY', ?, ?, ?, ?, 'canary promoted')
                """,
                (grade_code, prev_ver, version, new_epoch, now_ts),
            )
            updated = conn.execute(
                "SELECT * FROM grade_policies WHERE grade_code = ? AND version = ?",
                (grade_code, version),
            ).fetchone()
            return self._row_to_policy(updated)

    def rollback_policy(
        self,
        grade_code: str,
        target_version: int | None = None,
        reason: str = "operator rollback",
    ) -> GradePolicyVersion:
        now_ts = time.time()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            active = conn.execute(
                "SELECT * FROM grade_policies WHERE grade_code = ? AND status = ?",
                (grade_code, PolicyStatus.ACTIVE.value),
            ).fetchone()
            if active is None:
                raise PolicyNotFoundError(f"no active policy for grade {grade_code}")
            current_ver = int(active["version"])
            if target_version is None:
                candidate = conn.execute(
                    """
                    SELECT * FROM grade_policies
                    WHERE grade_code = ? AND version < ?
                    ORDER BY version DESC LIMIT 1
                    """,
                    (grade_code, current_ver),
                ).fetchone()
            else:
                candidate = conn.execute(
                    "SELECT * FROM grade_policies WHERE grade_code = ? AND version = ?",
                    (grade_code, int(target_version)),
                ).fetchone()
            if candidate is None:
                raise PolicyNotFoundError(f"cannot rollback grade {grade_code} to target {target_version}")
            restored_ver = int(candidate["version"])
            new_epoch = self._next_epoch(conn)
            conn.execute(
                "UPDATE grade_policies SET status = ? WHERE grade_code = ? AND status = ?",
                (PolicyStatus.ROLLED_BACK.value, grade_code, PolicyStatus.ACTIVE.value),
            )
            conn.execute(
                "UPDATE grade_policies SET status = ? WHERE grade_code = ? AND status = ?",
                (PolicyStatus.ARCHIVED.value, grade_code, PolicyStatus.CANARY.value),
            )
            conn.execute(
                """
                UPDATE grade_policies
                SET status = ?, policy_epoch = ?, canary_ratio = 0.0
                WHERE grade_code = ? AND version = ?
                """,
                (PolicyStatus.ACTIVE.value, new_epoch, grade_code, restored_ver),
            )
            conn.execute(
                """
                INSERT INTO policy_audit_log (
                    grade_code, event_type, from_version, to_version, policy_epoch, event_ts, reason
                ) VALUES (?, 'ROLLBACK', ?, ?, ?, ?, ?)
                """,
                (grade_code, current_ver, restored_ver, new_epoch, now_ts, reason),
            )
            restored = conn.execute(
                "SELECT * FROM grade_policies WHERE grade_code = ? AND version = ?",
                (grade_code, restored_ver),
            ).fetchone()
            return self._row_to_policy(restored)

    def get_active_policy(self, grade_code: str, slab_key: str | None = None) -> GradePolicyVersion:
        with self._lock, self._connect() as conn:
            active_row = conn.execute(
                "SELECT * FROM grade_policies WHERE grade_code = ? AND status = ?",
                (grade_code, PolicyStatus.ACTIVE.value),
            ).fetchone()
            if active_row is None:
                raise PolicyNotFoundError(f"active policy not found for grade {grade_code}")
            if slab_key is not None:
                canary_row = conn.execute(
                    "SELECT * FROM grade_policies WHERE grade_code = ? AND status = ? ORDER BY version DESC LIMIT 1",
                    (grade_code, PolicyStatus.CANARY.value),
                ).fetchone()
                if canary_row is not None:
                    ratio = float(canary_row["canary_ratio"])
                    bucket = int(hashlib.sha256(f"{grade_code}:{slab_key}".encode("utf-8")).hexdigest()[:8], 16)
                    if (bucket / 0xFFFFFFFF) < ratio:
                        return self._row_to_policy(canary_row)
            return self._row_to_policy(active_row)

    def list_active_policies(self) -> list[GradePolicyVersion]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM grade_policies WHERE status = ? ORDER BY grade_code ASC",
                (PolicyStatus.ACTIVE.value,),
            ).fetchall()
            return [self._row_to_policy(row) for row in rows]

    def get_policy_history(self, grade_code: str) -> list[GradePolicyVersion]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM grade_policies WHERE grade_code = ? ORDER BY version ASC",
                (grade_code,),
            ).fetchall()
            return [self._row_to_policy(row) for row in rows]

    def record_decision_idempotent(
        self,
        snapshot: DecisionSnapshotRecord,
    ) -> tuple[DecisionSnapshotRecord, bool]:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM decision_snapshots WHERE idempotency_key = ?",
                (snapshot.idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._row_to_snapshot(existing), False
            conn.execute(
                """
                INSERT INTO decision_snapshots (
                    idempotency_key, slab_id, heat_id, grade_code, policy_version, policy_epoch,
                    action, calibrated_prob, is_ood, drift_level, expected_cost,
                    payload_digest, recorded_ts, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.idempotency_key,
                    snapshot.slab_id,
                    snapshot.heat_id,
                    snapshot.grade_code,
                    snapshot.policy_version,
                    snapshot.policy_epoch,
                    snapshot.action,
                    snapshot.calibrated_prob,
                    1 if snapshot.is_ood else 0,
                    snapshot.drift_level,
                    snapshot.expected_cost,
                    snapshot.payload_digest,
                    snapshot.recorded_ts,
                    json.dumps(snapshot.details, sort_keys=True),
                ),
            )
            return snapshot, True

    def query_decisions(
        self,
        grade_code: str | None = None,
        slab_id: str | None = None,
        limit: int = 100,
    ) -> list[DecisionSnapshotRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if grade_code:
            clauses.append("grade_code = ?")
            params.append(grade_code)
        if slab_id:
            clauses.append("slab_id = ?")
            params.append(slab_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM decision_snapshots {where_sql} ORDER BY recorded_ts DESC, idempotency_key ASC LIMIT ?",
                tuple(params),
            ).fetchall()
            return [self._row_to_snapshot(row) for row in rows]

    def record_lab_feedback(self, record: LabFeedbackRecord) -> LabFeedbackRecord:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO lab_feedback (
                    feedback_id, slab_id, grade_code, confirmed_defect,
                    event_ts, arrival_ts, retracted_at, source_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.feedback_id,
                    record.slab_id,
                    record.grade_code,
                    1 if record.confirmed_defect else 0,
                    record.event_ts,
                    record.arrival_ts,
                    record.retracted_at,
                    record.source_note,
                ),
            )
            return record

    def retract_lab_feedback(self, feedback_id: str, retracted_ts: float) -> LabFeedbackRecord:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM lab_feedback WHERE feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            if row is None:
                raise PolicyNotFoundError(f"lab feedback {feedback_id} not found")
            conn.execute(
                "UPDATE lab_feedback SET retracted_at = ? WHERE feedback_id = ?",
                (float(retracted_ts), feedback_id),
            )
            updated = conn.execute(
                "SELECT * FROM lab_feedback WHERE feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            return self._row_to_feedback(updated)

    def list_lab_feedback(self, grade_code: str, include_retracted: bool = False) -> list[LabFeedbackRecord]:
        sql = "SELECT * FROM lab_feedback WHERE grade_code = ?"
        if not include_retracted:
            sql += " AND retracted_at IS NULL"
        sql += " ORDER BY event_ts ASC, feedback_id ASC"
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, (grade_code,)).fetchall()
            return [self._row_to_feedback(row) for row in rows]

    def ledger_health(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0])
            policies = int(conn.execute("SELECT COUNT(*) FROM grade_policies").fetchone()[0])
            decisions = int(conn.execute("SELECT COUNT(*) FROM decision_snapshots").fetchone()[0])
            feedbacks = int(conn.execute("SELECT COUNT(*) FROM lab_feedback").fetchone()[0])
            epoch = int(conn.execute("SELECT current_epoch FROM epoch_counter WHERE id = 1").fetchone()[0])
            return {
                "journal_mode": mode,
                "policy_rows": policies,
                "decision_rows": decisions,
                "feedback_rows": feedbacks,
                "current_epoch": epoch,
            }
