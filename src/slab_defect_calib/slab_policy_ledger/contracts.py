"""Data contracts for steel-grade calibration policies, lab feedback, and decision snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any


class PolicyStatus(str, Enum):
    ACTIVE = "ACTIVE"
    CANARY = "CANARY"
    ROLLED_BACK = "ROLLED_BACK"
    ARCHIVED = "ARCHIVED"


class PolicyLedgerError(Exception):
    """Base error raised by the policy ledger."""


class OptimisticLockConflictError(PolicyLedgerError):
    """Raised when an update expected_version does not match the persisted latest version."""


class PolicyNotFoundError(PolicyLedgerError):
    """Raised when a requested steel-grade policy or version does not exist."""


def _require_finite_float(name: str, value: float, positive: bool = False) -> float:
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and num <= 0.0:
        raise ValueError(f"{name} must be positive, got {num}")
    return num


@dataclass(frozen=True)
class GradePolicyVersion:
    grade_code: str
    version: int
    policy_epoch: int
    status: PolicyStatus
    temperature: float
    slope: float
    intercept: float
    spot_threshold: float
    full_threshold: float
    scrap_threshold: float
    feature_scales: dict[str, float] = field(default_factory=dict)
    feature_offsets: dict[str, float] = field(default_factory=dict)
    canary_ratio: float = 0.0
    created_ts: float = 0.0
    note: str = ""

    def validate(self) -> None:
        if not self.grade_code or not self.grade_code.strip():
            raise ValueError("grade_code must be non-empty")
        if self.version < 1 or self.policy_epoch < 1:
            raise ValueError("version and policy_epoch must be >= 1")
        _require_finite_float("temperature", self.temperature, positive=True)
        _require_finite_float("slope", self.slope)
        _require_finite_float("intercept", self.intercept)
        spot = _require_finite_float("spot_threshold", self.spot_threshold)
        full = _require_finite_float("full_threshold", self.full_threshold)
        scrap = _require_finite_float("scrap_threshold", self.scrap_threshold)
        if not (0.0 < spot < full < scrap < 1.0):
            raise ValueError("thresholds must satisfy 0 < spot < full < scrap < 1")
        if not (0.0 <= self.canary_ratio <= 1.0):
            raise ValueError("canary_ratio must lie within [0.0, 1.0]")
        for channel, scale in self.feature_scales.items():
            _require_finite_float(f"feature_scales[{channel}]", scale, positive=True)
        for channel, offset in self.feature_offsets.items():
            _require_finite_float(f"feature_offsets[{channel}]", offset)

    def cache_token(self) -> tuple[str, int, int]:
        return (self.grade_code, self.version, self.policy_epoch)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_code": self.grade_code,
            "version": self.version,
            "policy_epoch": self.policy_epoch,
            "status": self.status.value,
            "temperature": self.temperature,
            "slope": self.slope,
            "intercept": self.intercept,
            "spot_threshold": self.spot_threshold,
            "full_threshold": self.full_threshold,
            "scrap_threshold": self.scrap_threshold,
            "feature_scales": dict(sorted(self.feature_scales.items())),
            "feature_offsets": dict(sorted(self.feature_offsets.items())),
            "canary_ratio": self.canary_ratio,
            "created_ts": self.created_ts,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GradePolicyVersion:
        obj = cls(
            grade_code=str(payload["grade_code"]),
            version=int(payload["version"]),
            policy_epoch=int(payload["policy_epoch"]),
            status=PolicyStatus(str(payload["status"])),
            temperature=float(payload["temperature"]),
            slope=float(payload["slope"]),
            intercept=float(payload["intercept"]),
            spot_threshold=float(payload["spot_threshold"]),
            full_threshold=float(payload["full_threshold"]),
            scrap_threshold=float(payload["scrap_threshold"]),
            feature_scales={str(k): float(v) for k, v in dict(payload.get("feature_scales", {})).items()},
            feature_offsets={str(k): float(v) for k, v in dict(payload.get("feature_offsets", {})).items()},
            canary_ratio=float(payload.get("canary_ratio", 0.0)),
            created_ts=float(payload.get("created_ts", 0.0)),
            note=str(payload.get("note", "")),
        )
        obj.validate()
        return obj


@dataclass(frozen=True)
class PolicyPublishRequest:
    grade_code: str
    expected_version: int
    temperature: float
    slope: float
    intercept: float
    spot_threshold: float
    full_threshold: float
    scrap_threshold: float
    feature_scales: dict[str, float] = field(default_factory=dict)
    feature_offsets: dict[str, float] = field(default_factory=dict)
    canary_ratio: float = 0.0
    activate_immediately: bool = True
    note: str = ""

    def validate(self) -> None:
        if not self.grade_code or not self.grade_code.strip():
            raise ValueError("grade_code must be non-empty")
        if self.expected_version < 0:
            raise ValueError("expected_version must be >= 0")
        _require_finite_float("temperature", self.temperature, positive=True)
        _require_finite_float("slope", self.slope)
        _require_finite_float("intercept", self.intercept)
        if not (0.0 < self.spot_threshold < self.full_threshold < self.scrap_threshold < 1.0):
            raise ValueError("thresholds must satisfy 0 < spot < full < scrap < 1")
        if not (0.0 <= self.canary_ratio <= 1.0):
            raise ValueError("canary_ratio must lie within [0.0, 1.0]")
        for channel, scale in self.feature_scales.items():
            _require_finite_float(f"feature_scales[{channel}]", scale, positive=True)
        for channel, offset in self.feature_offsets.items():
            _require_finite_float(f"feature_offsets[{channel}]", offset)


@dataclass(frozen=True)
class DecisionSnapshotRecord:
    idempotency_key: str
    slab_id: str
    heat_id: str
    grade_code: str
    policy_version: int
    policy_epoch: int
    action: str
    calibrated_prob: float
    is_ood: bool
    drift_level: str
    expected_cost: float
    payload_digest: str
    recorded_ts: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "idempotency_key": self.idempotency_key,
            "slab_id": self.slab_id,
            "heat_id": self.heat_id,
            "grade_code": self.grade_code,
            "policy_version": self.policy_version,
            "policy_epoch": self.policy_epoch,
            "action": self.action,
            "calibrated_prob": self.calibrated_prob,
            "is_ood": self.is_ood,
            "drift_level": self.drift_level,
            "expected_cost": self.expected_cost,
            "payload_digest": self.payload_digest,
            "recorded_ts": self.recorded_ts,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class LabFeedbackRecord:
    feedback_id: str
    slab_id: str
    grade_code: str
    confirmed_defect: bool
    event_ts: float
    arrival_ts: float
    retracted_at: float | None = None
    source_note: str = ""

    def is_visible_at(self, event_cutoff_ts: float, knowledge_ts: float) -> bool:
        if self.event_ts > event_cutoff_ts or self.arrival_ts > knowledge_ts:
            return False
        if self.retracted_at is not None and self.retracted_at <= knowledge_ts:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "feedback_id": self.feedback_id,
            "slab_id": self.slab_id,
            "grade_code": self.grade_code,
            "confirmed_defect": self.confirmed_defect,
            "event_ts": self.event_ts,
            "arrival_ts": self.arrival_ts,
            "retracted_at": self.retracted_at,
            "source_note": self.source_note,
        }
