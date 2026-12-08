"""Continuous caster line-scan signal ingestion, unit harmonization, and 3-state missingness."""

from .contracts import (
    CameraPosition,
    DecodedFeature,
    FeatureState,
    IngestBatchSummary,
    IngestValidationError,
    NormalizedSlabRecord,
    RawSlabObservation,
)
from .service import CasterSignalIngestor

__all__ = [
    "CameraPosition",
    "CasterSignalIngestor",
    "DecodedFeature",
    "FeatureState",
    "IngestBatchSummary",
    "IngestValidationError",
    "NormalizedSlabRecord",
    "RawSlabObservation",
]
