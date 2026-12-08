"""Data contracts for order-invariant channel moments and cross-channel covariance summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


class MomentError(ValueError):
    """Raised when merging incompatible or invalid statistical moment states."""


@dataclass(frozen=True)
class ChannelMoments:
    channel: str
    count: int
    anchor: float
    shifted_mean: float
    m2: float
    m3: float
    m4: float
    min_val: float
    max_val: float

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.anchor + self.shifted_mean

    @property
    def population_variance(self) -> float:
        if self.count <= 1:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def sample_variance(self) -> float:
        if self.count <= 1:
            return 0.0
        return max(0.0, self.m2 / (self.count - 1))

    @property
    def population_std(self) -> float:
        return math.sqrt(self.population_variance)

    @property
    def sample_std(self) -> float:
        return math.sqrt(self.sample_variance)

    @property
    def skewness(self) -> float:
        if self.count < 3 or self.m2 <= 1e-24:
            return 0.0
        denom = math.pow(self.m2, 1.5)
        if denom <= 0.0 or not math.isfinite(denom):
            return 0.0
        return math.sqrt(self.count) * self.m3 / denom

    @property
    def excess_kurtosis(self) -> float:
        if self.count < 4 or self.m2 <= 1e-24:
            return 0.0
        denom = self.m2 * self.m2
        if denom <= 0.0 or not math.isfinite(denom):
            return 0.0
        return (self.count * self.m4 / denom) - 3.0

    def is_constant(self, tol: float = 1e-12) -> bool:
        if self.count <= 1:
            return True
        return self.population_std <= tol

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "count": self.count,
            "mean": self.mean,
            "population_variance": self.population_variance,
            "sample_variance": self.sample_variance,
            "population_std": self.population_std,
            "skewness": self.skewness,
            "excess_kurtosis": self.excess_kurtosis,
            "min_val": self.min_val if self.count > 0 else None,
            "max_val": self.max_val if self.count > 0 else None,
        }


@dataclass(frozen=True)
class PairCovariance:
    channel_a: str
    channel_b: str
    count: int
    anchor_a: float
    shifted_mean_a: float
    anchor_b: float
    shifted_mean_b: float
    c_ab: float

    @property
    def population_covariance(self) -> float:
        if self.count <= 1:
            return 0.0
        return self.c_ab / self.count

    @property
    def sample_covariance(self) -> float:
        if self.count <= 1:
            return 0.0
        return self.c_ab / (self.count - 1)

    def correlation(self, std_a: float, std_b: float) -> float:
        if self.count <= 1 or std_a <= 1e-12 or std_b <= 1e-12:
            return 0.0
        raw = self.population_covariance / (std_a * std_b)
        return max(-1.0, min(1.0, raw))

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_a": self.channel_a,
            "channel_b": self.channel_b,
            "count": self.count,
            "population_covariance": self.population_covariance,
            "sample_covariance": self.sample_covariance,
        }


@dataclass(frozen=True)
class GradeMomentSummary:
    grade_code: str
    record_count: int
    channels: dict[str, ChannelMoments] = field(default_factory=dict)
    covariances: dict[tuple[str, str], PairCovariance] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade_code": self.grade_code,
            "record_count": self.record_count,
            "channels": {k: v.to_dict() for k, v in sorted(self.channels.items())},
            "covariances": {
                f"{a}:{b}": cov.to_dict() for (a, b), cov in sorted(self.covariances.items())
            },
        }
