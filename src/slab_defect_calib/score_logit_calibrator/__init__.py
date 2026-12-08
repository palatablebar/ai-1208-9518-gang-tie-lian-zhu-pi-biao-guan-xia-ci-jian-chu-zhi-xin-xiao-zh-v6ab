"""Overflow-safe logit probability calibration and out-of-distribution anomaly detection."""

from .contracts import (
    CalibratedSlabScore,
    CalibrationCurveSummary,
    CalibrationError,
    OodDiagnostic,
)
from .service import (
    ScoreLogitCalibrator,
    stable_log_sigmoid,
    stable_log_sum_exp,
    stable_sigmoid,
    stable_softmax,
)

__all__ = [
    "CalibratedSlabScore",
    "CalibrationCurveSummary",
    "CalibrationError",
    "OodDiagnostic",
    "ScoreLogitCalibrator",
    "stable_log_sigmoid",
    "stable_log_sum_exp",
    "stable_sigmoid",
    "stable_softmax",
]
