"""Data contracts for causal sliding-window drift monitoring across casting heats."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class DriftSeverity(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    DEGENERATE_SAFE = "DEGENERATE_SAFE"


class WindowHealth(str, Enum):
    HEALTHY = "HEALTHY"
    EMPTY = "EMPTY"
    INSUFFICIENT_SAMPLES = "INSUFFICIENT_SAMPLES"
    ALL_QUALIFIED = "ALL_QUALIFIED"
    ALL_DEFECTIVE = "ALL_DEFECTIVE"


class DriftError(ValueError):
    """Raised when drift detector configuration or inputs are invalid."""


@dataclass(frozen=True)
class DriftObservationEntry:
    slab_id: str
    heat_id: str
    grade_code: str
    cast_ts: float
    ingest_ts: float
    calibrated_prob: float
    is_ood: bool
    policy_version: int
    policy_epoch: int

    def is_visible_in_window(
        self,
        window_start_ts: float,
        window_end_ts: float,
        knowledge_ts: float,
    ) -> bool:
        return (
            window_start_ts <= self.cast_ts <= window_end_ts
            and self.ingest_ts <= knowledge_ts
        )


@dataclass(frozen=True)
class DriftBaselineSnapshot:
    grade_code: str
    policy_version: int
    policy_epoch: int
    bin_proportions: tuple[float, ...]
    mean_prob: float
    std_prob: float
    sample_count: int

    def cache_token(self) -> tuple[str, int, int]:
        return (self.grade_code, self.policy_version, self.policy_epoch)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_code": self.grade_code,
            "policy_version": self.policy_version,
            "policy_epoch": self.policy_epoch,
            "bin_proportions": list(self.bin_proportions),
            "mean_prob": self.mean_prob,
            "std_prob": self.std_prob,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class HeatDriftReport:
    grade_code: str
    policy_version: int
    policy_epoch: int
    window_start_ts: float
    window_end_ts: float
    knowledge_ts: float
    sample_count: int
    positive_count: int
    negative_count: int
    ood_count: int
    lab_feedback_count: int
    lab_confirmed_rate: float | None
    predicted_mean_prob: float
    psi_score: float
    wasserstein_1d: float
    rate_delta: float
    severity: DriftSeverity
    window_health: WindowHealth
    degenerate_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_code": self.grade_code,
            "policy_version": self.policy_version,
            "policy_epoch": self.policy_epoch,
            "window_start_ts": self.window_start_ts,
            "window_end_ts": self.window_end_ts,
            "knowledge_ts": self.knowledge_ts,
            "sample_count": self.sample_count,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "ood_count": self.ood_count,
            "lab_feedback_count": self.lab_feedback_count,
            "lab_confirmed_rate": self.lab_confirmed_rate,
            "predicted_mean_prob": self.predicted_mean_prob,
            "psi_score": self.psi_score,
            "wasserstein_1d": self.wasserstein_1d,
            "rate_delta": self.rate_delta,
            "severity": self.severity.value,
            "window_health": self.window_health.value,
            "degenerate_note": self.degenerate_note,
        }
