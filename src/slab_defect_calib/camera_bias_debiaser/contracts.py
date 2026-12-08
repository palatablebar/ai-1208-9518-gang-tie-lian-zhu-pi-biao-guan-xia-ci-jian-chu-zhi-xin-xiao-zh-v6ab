"""Data contracts for multi-camera propensity debiasing and rare steel-grade shrinkage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class DebiaserError(ValueError):
    """Raised when propensity weights or camera strata parameters are invalid."""


@dataclass(frozen=True)
class CameraStratumStats:
    camera_id: str
    sample_count: int
    propensity: float
    stabilized_weight: float
    raw_positive_rate: float
    weighted_logit_mean: float
    effective_sample_size: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "sample_count": self.sample_count,
            "propensity": self.propensity,
            "stabilized_weight": self.stabilized_weight,
            "raw_positive_rate": self.raw_positive_rate,
            "weighted_logit_mean": self.weighted_logit_mean,
            "effective_sample_size": self.effective_sample_size,
        }


@dataclass(frozen=True)
class GradePriorEstimate:
    grade_code: str
    sample_count: int
    effective_sample_size: float
    raw_defect_rate: float
    debiased_defect_rate: float
    global_prior_rate: float
    shrunk_defect_rate: float
    shrinkage_weight: float
    logit_prior_shift: float
    camera_breakdown: dict[str, CameraStratumStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_code": self.grade_code,
            "sample_count": self.sample_count,
            "effective_sample_size": self.effective_sample_size,
            "raw_defect_rate": self.raw_defect_rate,
            "debiased_defect_rate": self.debiased_defect_rate,
            "global_prior_rate": self.global_prior_rate,
            "shrunk_defect_rate": self.shrunk_defect_rate,
            "shrinkage_weight": self.shrinkage_weight,
            "logit_prior_shift": self.logit_prior_shift,
            "camera_breakdown": {k: v.to_dict() for k, v in sorted(self.camera_breakdown.items())},
        }


@dataclass(frozen=True)
class DebiasedSlabScore:
    slab_id: str
    grade_code: str
    camera_id: str
    raw_logit: float
    propensity: float
    sample_weight: float
    camera_offset_correction: float
    grade_shrinkage_shift: float
    adjusted_logit: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slab_id": self.slab_id,
            "grade_code": self.grade_code,
            "camera_id": self.camera_id,
            "raw_logit": self.raw_logit,
            "propensity": self.propensity,
            "sample_weight": self.sample_weight,
            "camera_offset_correction": self.camera_offset_correction,
            "grade_shrinkage_shift": self.grade_shrinkage_shift,
            "adjusted_logit": self.adjusted_logit,
        }
