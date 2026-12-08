"""Order-independent and chunk-independent online statistical moments engine."""

from .contracts import ChannelMoments, GradeMomentSummary, MomentError, PairCovariance
from .service import (
    OrderFreeMomentEngine,
    merge_channel_moments,
    merge_grade_summaries,
    merge_pair_covariance,
)

__all__ = [
    "ChannelMoments",
    "GradeMomentSummary",
    "MomentError",
    "OrderFreeMomentEngine",
    "PairCovariance",
    "merge_channel_moments",
    "merge_grade_summaries",
    "merge_pair_covariance",
]
