"""Continuous casting steel slab defect confidence calibration and order-invariant arbitration."""

from .coordinator import SlabCalibrationPipeline, load_default_config

__version__ = "1.0.0"

__all__ = [
    "SlabCalibrationPipeline",
    "__version__",
    "load_default_config",
]
