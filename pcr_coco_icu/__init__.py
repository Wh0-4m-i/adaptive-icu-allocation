"""Top-level package for PCR-COCO ICU resource allocation.

Exports key classes and functions for external use and CLI.
"""
from .config import (
    PCRThresholds,
    ShadowPriceConfig,
    OpsConfig,
    FairnessConfig,
    BanditConfig,
)
from .data_schemas import Patient, Resource, ICUState, AcuityTier, ResourceType
from .simulator import run_simulation, StressConfig, LOAD_REGIMES, LoadRegime

__all__ = [
    "PCRThresholds",
    "ShadowPriceConfig",
    "OpsConfig",
    "FairnessConfig",
    "BanditConfig",
    "Patient",
    "Resource",
    "ICUState",
    "AcuityTier",
    "ResourceType",
    "run_simulation",
    "StressConfig",
]

__version__ = "0.1.0"

