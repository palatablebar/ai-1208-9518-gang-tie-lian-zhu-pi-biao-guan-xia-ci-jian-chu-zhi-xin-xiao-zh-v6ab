"""Grade-scoped scale-invariant and shift-invariant feature normalizer with zero-variance protection."""

from .contracts import ChannelScaleProfile, GradeScalerState, ScaledSlabFeatures, ScalerError
from .service import GradeRobustScaler

__all__ = [
    "ChannelScaleProfile",
    "GradeRobustScaler",
    "GradeScalerState",
    "ScaledSlabFeatures",
    "ScalerError",
]
