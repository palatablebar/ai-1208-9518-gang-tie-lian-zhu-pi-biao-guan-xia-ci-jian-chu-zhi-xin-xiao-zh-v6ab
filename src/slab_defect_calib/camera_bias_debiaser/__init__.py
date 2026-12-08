"""Multi-camera illumination sampling debiasing and rare-grade prior shrinkage."""

from .contracts import CameraStratumStats, DebiasedSlabScore, DebiaserError, GradePriorEstimate
from .service import CameraBiasDebiaser

__all__ = [
    "CameraBiasDebiaser",
    "CameraStratumStats",
    "DebiasedSlabScore",
    "DebiaserError",
    "GradePriorEstimate",
]
