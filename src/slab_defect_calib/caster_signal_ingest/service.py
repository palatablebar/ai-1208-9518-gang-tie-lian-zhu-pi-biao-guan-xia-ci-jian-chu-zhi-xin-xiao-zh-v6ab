"""Out-of-order ingestion, physical unit normalization, and 3-state missingness decoding."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable

from .contracts import (
    CameraPosition,
    DecodedFeature,
    FeatureState,
    IngestBatchSummary,
    IngestValidationError,
    NormalizedSlabRecord,
    RawSlabObservation,
)

STANDARD_CHANNEL_UNITS: dict[str, str] = {
    "crack_depth_mm": "mm",
    "crack_length_mm": "mm",
    "slab_width_mm": "mm",
    "slab_temp_c": "C",
    "scale_thickness_um": "um",
    "illumination_lux": "lux",
    "casting_speed_m_min": "m/min",
}

NON_NEGATIVE_CHANNELS: frozenset[str] = frozenset(
    {
        "crack_depth_mm",
        "crack_length_mm",
        "slab_width_mm",
        "scale_thickness_um",
        "illumination_lux",
        "casting_speed_m_min",
    }
)

MISSING_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "null", "none", "missing", "-"})
STUCK_TOKENS: frozenset[str] = frozenset({"stuck", "fault", "err", "error", "overflow", "saturated"})
VALID_CAMERAS: frozenset[str] = frozenset(pos.value for pos in CameraPosition)


class CasterSignalIngestor:
    """Normalizes heterogeneous line-scan observations with causal timestamps and sentinel isolation."""

    def __init__(
        self,
        sentinel_values: Iterable[float] = (-999.0, -9999.0, 99999.0, -1.0),
        max_late_arrival_seconds: float = 3600.0,
        expected_channels: Iterable[str] | None = None,
    ) -> None:
        self._sentinels = frozenset(float(v) for v in sentinel_values)
        self._max_late_s = float(max_late_arrival_seconds)
        self._expected_channels = tuple(
            sorted(expected_channels)
            if expected_channels is not None
            else ("crack_depth_mm", "crack_length_mm", "slab_temp_c", "scale_thickness_um", "illumination_lux")
        )

    def _is_sentinel_value(self, channel: str, numeric_val: float) -> bool:
        if not math.isfinite(numeric_val):
            return True
        if numeric_val in self._sentinels:
            if numeric_val == -1.0 and channel not in NON_NEGATIVE_CHANNELS:
                return False
            return True
        if channel in NON_NEGATIVE_CHANNELS and numeric_val < -100.0:
            return True
        return False

    def _convert_unit(self, channel: str, value: float, raw_unit: str) -> tuple[float, str]:
        target_unit = STANDARD_CHANNEL_UNITS.get(channel, raw_unit or "unit")
        unit_key = raw_unit.strip().lower()
        if not unit_key or unit_key == target_unit.lower():
            return value, target_unit

        if target_unit == "mm":
            if unit_key in ("um", "micron", "microns"):
                return value * 1e-3, "mm"
            if unit_key == "cm":
                return value * 10.0, "mm"
            if unit_key == "m":
                return value * 1000.0, "mm"
            if unit_key in ("in", "inch", "inches"):
                return value * 25.4, "mm"

        if target_unit == "um":
            if unit_key == "mm":
                return value * 1000.0, "um"
            if unit_key == "nm":
                return value * 1e-3, "um"

        if target_unit == "C":
            if unit_key in ("k", "kelvin"):
                return value - 273.15, "C"
            if unit_key in ("f", "degf", "fahrenheit"):
                return (value - 32.0) * (5.0 / 9.0), "C"
            if unit_key in ("degc", "celsius"):
                return value, "C"

        if target_unit == "lux":
            if unit_key == "klux":
                return value * 1000.0, "lux"
            if unit_key == "mlux":
                return value * 1e-3, "lux"

        if target_unit == "m/min":
            if unit_key in ("mm/s", "mm_per_s"):
                return value * 0.06, "m/min"
            if unit_key in ("m/s", "m_per_s"):
                return value * 60.0, "m/min"

        raise IngestValidationError(f"unsupported unit {raw_unit!r} for channel {channel!r}")

    def _decode_channel(self, channel: str, raw_val: Any, unit: str) -> DecodedFeature:
        target_unit = STANDARD_CHANNEL_UNITS.get(channel, unit or "unit")
        if raw_val is None:
            return DecodedFeature(
                name=channel,
                value=None,
                state=FeatureState.MISSING_NOT_MEASURED,
                original_unit=unit,
                standard_unit=target_unit,
                raw_value=raw_val,
            )
        if isinstance(raw_val, str):
            token = raw_val.strip().lower()
            if token in MISSING_TOKENS:
                return DecodedFeature(
                    name=channel,
                    value=None,
                    state=FeatureState.MISSING_NOT_MEASURED,
                    original_unit=unit,
                    standard_unit=target_unit,
                    raw_value=raw_val,
                )
            if token in STUCK_TOKENS:
                return DecodedFeature(
                    name=channel,
                    value=None,
                    state=FeatureState.SENSOR_STUCK_SENTINEL,
                    original_unit=unit,
                    standard_unit=target_unit,
                    raw_value=raw_val,
                )
        try:
            numeric = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise IngestValidationError(f"channel {channel} has non-numeric value {raw_val!r}") from exc

        if self._is_sentinel_value(channel, numeric):
            return DecodedFeature(
                name=channel,
                value=None,
                state=FeatureState.SENSOR_STUCK_SENTINEL,
                original_unit=unit,
                standard_unit=target_unit,
                raw_value=raw_val,
            )

        converted, std_unit = self._convert_unit(channel, numeric, unit)
        if not math.isfinite(converted):
            return DecodedFeature(
                name=channel,
                value=None,
                state=FeatureState.SENSOR_STUCK_SENTINEL,
                original_unit=unit,
                standard_unit=std_unit,
                raw_value=raw_val,
            )
        return DecodedFeature(
            name=channel,
            value=converted,
            state=FeatureState.OBSERVED,
            original_unit=unit or std_unit,
            standard_unit=std_unit,
            raw_value=raw_val,
        )

    def _compute_digest(
        self,
        raw: RawSlabObservation,
        observed: dict[str, float],
        missing: tuple[str, ...],
        stuck: tuple[str, ...],
    ) -> str:
        canonical = {
            "slab_id": raw.slab_id,
            "heat_id": raw.heat_id,
            "grade_code": raw.grade_code,
            "camera_id": raw.camera_id,
            "cast_ts": round(raw.cast_ts, 6),
            "raw_logit": round(raw.raw_logit, 8),
            "defect_class": raw.defect_class,
            "observed": {k: round(v, 8) for k, v in sorted(observed.items())},
            "missing": list(missing),
            "stuck": list(stuck),
        }
        encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:24]

    def ingest_record(
        self,
        raw: RawSlabObservation | dict[str, Any],
        watermark_ts: float | None = None,
    ) -> NormalizedSlabRecord:
        obs = raw if isinstance(raw, RawSlabObservation) else RawSlabObservation.from_dict(raw)
        if not obs.slab_id or not obs.heat_id or not obs.grade_code:
            raise IngestValidationError("slab_id, heat_id, and grade_code must be non-empty")
        if obs.camera_id not in VALID_CAMERAS:
            raise IngestValidationError(f"unknown camera_id: {obs.camera_id}")
        if not (math.isfinite(obs.cast_ts) and math.isfinite(obs.ingest_ts)):
            raise IngestValidationError("cast_ts and ingest_ts must be finite numbers")
        if obs.cast_ts < 0.0 or obs.ingest_ts < 0.0:
            raise IngestValidationError("timestamps must be non-negative")
        if not math.isfinite(obs.raw_logit):
            raise IngestValidationError("raw_logit must be finite")

        channel_names = sorted(set(self._expected_channels) | set(obs.features.keys()))
        decoded: dict[str, DecodedFeature] = {}
        observed: dict[str, float] = {}
        missing: list[str] = []
        stuck: list[str] = []

        for ch in channel_names:
            raw_val = obs.features.get(ch, None)
            unit = obs.feature_units.get(ch, "")
            feat = self._decode_channel(ch, raw_val, unit)
            decoded[ch] = feat
            if feat.state is FeatureState.OBSERVED and feat.value is not None:
                observed[ch] = feat.value
            elif feat.state is FeatureState.MISSING_NOT_MEASURED:
                missing.append(ch)
            else:
                stuck.append(ch)

        arrival_lag_s = obs.ingest_ts - obs.cast_ts
        is_late = arrival_lag_s > self._max_late_s or (
            watermark_ts is not None and obs.cast_ts < float(watermark_ts)
        )
        total_channels = max(1, len(channel_names))
        stuck_ratio = len(stuck) / total_channels
        missing_tuple = tuple(missing)
        stuck_tuple = tuple(stuck)
        digest = self._compute_digest(obs, observed, missing_tuple, stuck_tuple)

        return NormalizedSlabRecord(
            slab_id=obs.slab_id,
            heat_id=obs.heat_id,
            grade_code=obs.grade_code,
            camera_id=obs.camera_id,
            cast_ts=obs.cast_ts,
            ingest_ts=obs.ingest_ts,
            arrival_lag_s=arrival_lag_s,
            is_late_arrival=is_late,
            raw_logit=obs.raw_logit,
            defect_class=obs.defect_class,
            features=decoded,
            observed_values=observed,
            missing_channels=missing_tuple,
            stuck_channels=stuck_tuple,
            stuck_ratio=stuck_ratio,
            payload_digest=digest,
        )

    def ingest_batch(
        self,
        records: Iterable[RawSlabObservation | dict[str, Any]],
        watermark_ts: float | None = None,
    ) -> IngestBatchSummary:
        accepted: list[NormalizedSlabRecord] = []
        quarantined: list[dict[str, Any]] = []
        reasons: dict[str, int] = {}
        late_count = 0

        for idx, item in enumerate(records):
            try:
                norm = self.ingest_record(item, watermark_ts=watermark_ts)
                accepted.append(norm)
                if norm.is_late_arrival:
                    late_count += 1
            except (IngestValidationError, ValueError, TypeError) as exc:
                reason_key = type(exc).__name__
                reasons[reason_key] = reasons.get(reason_key, 0) + 1
                quarantined.append({"index": idx, "error": str(exc), "reason": reason_key})

        accepted.sort(key=lambda rec: (rec.cast_ts, rec.slab_id, rec.camera_id))
        by_grade_lists: dict[str, list[NormalizedSlabRecord]] = {}
        by_heat_lists: dict[str, list[NormalizedSlabRecord]] = {}
        for rec in accepted:
            by_grade_lists.setdefault(rec.grade_code, []).append(rec)
            by_heat_lists.setdefault(rec.heat_id, []).append(rec)

        return IngestBatchSummary(
            accepted=tuple(accepted),
            quarantined=tuple(quarantined),
            late_arrivals=late_count,
            by_grade={k: tuple(v) for k, v in sorted(by_grade_lists.items())},
            by_heat={k: tuple(v) for k, v in sorted(by_heat_lists.items())},
            quarantine_reasons=reasons,
        )
