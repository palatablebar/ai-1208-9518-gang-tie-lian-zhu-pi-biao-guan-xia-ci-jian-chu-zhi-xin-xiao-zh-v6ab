"""Sliding-window causal heat drift detector with degenerate-batch protection."""

from .contracts import (
    DriftBaselineSnapshot,
    DriftError,
    DriftObservationEntry,
    DriftSeverity,
    HeatDriftReport,
    WindowHealth,
)
from .service import MillDriftDetector

__all__ = [
    "DriftBaselineSnapshot",
    "DriftError",
    "DriftObservationEntry",
    "DriftSeverity",
    "HeatDriftReport",
    "MillDriftDetector",
    "WindowHealth",
]
