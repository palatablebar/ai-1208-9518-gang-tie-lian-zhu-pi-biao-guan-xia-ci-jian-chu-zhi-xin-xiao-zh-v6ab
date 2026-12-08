"""Data contracts for continuous-caster line-scan observation intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FeatureState(str, Enum):
    OBSERVED = "observed"
    MISSING_NOT_MEASURED = "missing_not_measured"
    SENSOR_STUCK_SENTINEL = "sensor_stuck_sentinel"


class CameraPosition(str, Enum):
    TOP_WIDE = "TOP_WIDE"
    BOTTOM_WIDE = "BOTTOM_WIDE"
    NARROW_LEFT = "NARROW_LEFT"
    NARROW_RIGHT = "NARROW_RIGHT"
    CORNER_OBLIQUE = "CORNER_OBLIQUE"


class IngestValidationError(ValueError):
    """Raised when an incoming caster observation fails structural validation."""


@dataclass(frozen=True)
class RawSlabObservation:
    slab_id: str
    heat_id: str
    grade_code: str
    camera_id: str
    cast_ts: float
    ingest_ts: float
    raw_logit: float
    features: dict[str, Any] = field(default_factory=dict)
    feature_units: dict[str, str] = field(default_factory=dict)
    defect_class: str = "clean"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawSlabObservation:
        if not isinstance(payload, dict):
            raise IngestValidationError("observation payload must be a JSON object")
        for key in ("slab_id", "heat_id", "grade_code", "camera_id", "cast_ts", "raw_logit"):
            if key not in payload:
                raise IngestValidationError(f"missing required field: {key}")
        cast_ts = float(payload["cast_ts"])
        ingest_ts = float(payload.get("ingest_ts", cast_ts))
        return cls(
            slab_id=str(payload["slab_id"]).strip(),
            heat_id=str(payload["heat_id"]).strip(),
            grade_code=str(payload["grade_code"]).strip().upper(),
            camera_id=str(payload["camera_id"]).strip().upper(),
            cast_ts=cast_ts,
            ingest_ts=ingest_ts,
            raw_logit=float(payload["raw_logit"]),
            features=dict(payload.get("features") or {}),
            feature_units={str(k): str(v) for k, v in dict(payload.get("feature_units") or {}).items()},
            defect_class=str(payload.get("defect_class", "clean")).strip().lower(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "slab_id": self.slab_id,
            "heat_id": self.heat_id,
            "grade_code": self.grade_code,
            "camera_id": self.camera_id,
            "cast_ts": self.cast_ts,
            "ingest_ts": self.ingest_ts,
            "raw_logit": self.raw_logit,
            "features": dict(self.features),
            "feature_units": dict(self.feature_units),
            "defect_class": self.defect_class,
        }


@dataclass(frozen=True)
class DecodedFeature:
    name: str
    value: float | None
    state: FeatureState
    original_unit: str
    standard_unit: str
    raw_value: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "state": self.state.value,
            "original_unit": self.original_unit,
            "standard_unit": self.standard_unit,
        }


@dataclass(frozen=True)
class NormalizedSlabRecord:
    slab_id: str
    heat_id: str
    grade_code: str
    camera_id: str
    cast_ts: float
    ingest_ts: float
    arrival_lag_s: float
    is_late_arrival: bool
    raw_logit: float
    defect_class: str
    features: dict[str, DecodedFeature]
    observed_values: dict[str, float]
    missing_channels: tuple[str, ...]
    stuck_channels: tuple[str, ...]
    stuck_ratio: float
    payload_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slab_id": self.slab_id,
            "heat_id": self.heat_id,
            "grade_code": self.grade_code,
            "camera_id": self.camera_id,
            "cast_ts": self.cast_ts,
            "ingest_ts": self.ingest_ts,
            "arrival_lag_s": self.arrival_lag_s,
            "is_late_arrival": self.is_late_arrival,
            "raw_logit": self.raw_logit,
            "defect_class": self.defect_class,
            "observed_values": dict(sorted(self.observed_values.items())),
            "missing_channels": list(self.missing_channels),
            "stuck_channels": list(self.stuck_channels),
            "stuck_ratio": self.stuck_ratio,
            "payload_digest": self.payload_digest,
        }


@dataclass(frozen=True)
class IngestBatchSummary:
    accepted: tuple[NormalizedSlabRecord, ...]
    quarantined: tuple[dict[str, Any], ...]
    late_arrivals: int
    by_grade: dict[str, tuple[NormalizedSlabRecord, ...]]
    by_heat: dict[str, tuple[NormalizedSlabRecord, ...]]
    quarantine_reasons: dict[str, int]
