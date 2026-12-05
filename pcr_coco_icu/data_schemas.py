from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class AcuityTier(str, Enum):
    critical = "critical"
    serious = "serious"
    stable = "stable"


class ResourceType(str, Enum):
    icu_bed = "icu_bed"
    vent = "vent"
    crrt = "crrt"
    ecmo = "ecmo"


@dataclass
class Patient:
    """Patient schema for simulation/scoring.

    Attributes:
        pid: Unique patient ID.
        acuity_tier: Acuity tier classification.
        severity_score: Severity in [0, 1].
        diagnosis: String label for diagnosis category.
        features: Additional numeric features for models.
        group: Optional group label for fairness metrics.
    """

    pid: str
    acuity_tier: AcuityTier
    severity_score: float
    diagnosis: str
    features: Dict[str, float] = field(default_factory=dict)
    group: Optional[str] = None

    def validate(self) -> None:
        if not (0.0 <= self.severity_score <= 1.0):
            raise ValueError("severity_score must be in [0,1]")


@dataclass
class Resource:
    """Resource schema representing ICU assets.

    Attributes:
        rid: Unique resource ID.
        rtype: Resource type, e.g., icu_bed, vent.
        unit: Hospital unit for the resource.
        capability: Capability flags (e.g., isolation, neuro-friendly).
        resilience_rank: Scarcity/uniqueness factor (higher means more scarce).
    """

    rid: str
    rtype: ResourceType
    unit: str
    capability: Dict[str, bool] = field(default_factory=dict)
    resilience_rank: float = 1.0

    def validate(self) -> None:
        if self.resilience_rank <= 0:
            raise ValueError("resilience_rank must be positive")


@dataclass
class ICUState:
    """State of the ICU environment at a time tick.

    Attributes:
        time: Current time in integer hours.
        occupancy_by_unit: Fractional occupancy per unit in [0,1.5] (overtime allows >1).
        queue_depth: Number/proxy of patients waiting.
        arrival_rate: Poisson rate proxy for incoming patients.
    """

    time: int
    occupancy_by_unit: Dict[str, float]
    queue_depth: float
    arrival_rate: float

    def occupancy_avg(self) -> float:
        if not self.occupancy_by_unit:
            return 0.0
        vals = list(self.occupancy_by_unit.values())
        return sum(vals) / len(vals)

