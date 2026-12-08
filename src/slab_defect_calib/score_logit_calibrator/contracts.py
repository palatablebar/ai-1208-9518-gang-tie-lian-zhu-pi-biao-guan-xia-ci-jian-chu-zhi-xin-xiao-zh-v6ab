"""Data contracts for overflow-safe probability calibration and OOD inspection diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class CalibrationError(ValueError):
    """Raised when calibration inputs or curve parameters are invalid."""


@dataclass(frozen=True)
class OodDiagnostic:
    is_ood: bool
    feature_distance: float
    max_abs_z: float
    stuck_ratio: float
    logit_support_gap: float
    trust_factor: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_ood": self.is_ood,
            "feature_distance": self.feature_distance,
            "max_abs_z": self.max_abs_z,
            "stuck_ratio": self.stuck_ratio,
            "logit_support_gap": self.logit_support_gap,
            "trust_factor": self.trust_factor,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class CalibratedSlabScore:
    slab_id: str
    grade_code: str
    policy_version: int
    policy_epoch: int
    raw_logit: float
    adjusted_logit: float
    scaled_logit: float
    uncalibrated_prob: float
    calibrated_prob: float
    uncertainty_band: float
    class_probs: dict[str, float]
    ood: OodDiagnostic

    def to_dict(self) -> dict[str, Any]:
        return {
            "slab_id": self.slab_id,
            "grade_code": self.grade_code,
            "policy_version": self.policy_version,
            "policy_epoch": self.policy_epoch,
            "raw_logit": self.raw_logit,
            "adjusted_logit": self.adjusted_logit,
            "scaled_logit": self.scaled_logit,
            "uncalibrated_prob": self.uncalibrated_prob,
            "calibrated_prob": self.calibrated_prob,
            "uncertainty_band": self.uncertainty_band,
            "class_probs": dict(sorted(self.class_probs.items())),
            "ood": self.ood.to_dict(),
        }


@dataclass(frozen=True)
class CalibrationCurveSummary:
    grade_code: str
    policy_version: int
    policy_epoch: int
    bin_edges: tuple[float, ...]
    bin_rates: tuple[float, ...]
    ece: float
    brier_score: float
    sample_count: int

    def cache_token(self) -> tuple[str, int, int]:
        return (self.grade_code, self.policy_version, self.policy_epoch)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_code": self.grade_code,
            "policy_version": self.policy_version,
            "policy_epoch": self.policy_epoch,
            "bin_edges": list(self.bin_edges),
            "bin_rates": list(self.bin_rates),
            "ece": self.ece,
            "brier_score": self.brier_score,
            "sample_count": self.sample_count,
        }
