"""Data contracts for steel-grade feature scaling profiles and normalized slab vectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from slab_defect_calib.order_free_moments.contracts import GradeMomentSummary


class ScalerError(ValueError):
    """Raised when scaling cannot be computed due to incompatible policy or grade state."""


@dataclass(frozen=True)
class ChannelScaleProfile:
    channel: str
    center: float
    spread: float
    robust_median: float
    robust_iqr: float
    sample_count: int
    is_constant: bool
    policy_scale: float
    policy_offset: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "center": self.center,
            "spread": self.spread,
            "robust_median": self.robust_median,
            "robust_iqr": self.robust_iqr,
            "sample_count": self.sample_count,
            "is_constant": self.is_constant,
            "policy_scale": self.policy_scale,
            "policy_offset": self.policy_offset,
        }


@dataclass(frozen=True)
class GradeScalerState:
    grade_code: str
    policy_version: int
    policy_epoch: int
    record_count: int
    channels: dict[str, ChannelScaleProfile]
    moments: GradeMomentSummary
    constant_channels: tuple[str, ...] = field(default_factory=tuple)

    def cache_token(self) -> tuple[str, int, int]:
        return (self.grade_code, self.policy_version, self.policy_epoch)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_code": self.grade_code,
            "policy_version": self.policy_version,
            "policy_epoch": self.policy_epoch,
            "record_count": self.record_count,
            "constant_channels": list(self.constant_channels),
            "channels": {k: v.to_dict() for k, v in sorted(self.channels.items())},
        }


@dataclass(frozen=True)
class ScaledSlabFeatures:
    slab_id: str
    grade_code: str
    policy_version: int
    policy_epoch: int
    z_scores: dict[str, float]
    robust_scores: dict[str, float]
    constant_channels: tuple[str, ...]
    missing_channels: tuple[str, ...]
    stuck_channels: tuple[str, ...]
    feature_norm_l2: float
    max_abs_z: float
    stuck_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slab_id": self.slab_id,
            "grade_code": self.grade_code,
            "policy_version": self.policy_version,
            "policy_epoch": self.policy_epoch,
            "z_scores": dict(sorted(self.z_scores.items())),
            "robust_scores": dict(sorted(self.robust_scores.items())),
            "constant_channels": list(self.constant_channels),
            "missing_channels": list(self.missing_channels),
            "stuck_channels": list(self.stuck_channels),
            "feature_norm_l2": self.feature_norm_l2,
            "max_abs_z": self.max_abs_z,
            "stuck_ratio": self.stuck_ratio,
        }
