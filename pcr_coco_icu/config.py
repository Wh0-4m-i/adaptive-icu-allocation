from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class PCRThresholds:
    """Configuration for PCR thresholding and penalty weight."""

    tau_mort: float = 0.22
    theta: float = 0.65
    alpha: float = 0.85
    w_pcr: float = 0.25


@dataclass
class ShadowPriceConfig:
    """Config for shadow price EWMA and initial prices per unit."""

    gamma: float = 0.15
    initial_pi_by_unit: Dict[str, float] = field(
        default_factory=lambda: {"MICU": 1.0, "SICU": 1.0, "NeuroICU": 1.0}
    )


@dataclass
class FairnessConfig:
    """Fairness knobs used by ops penalty and metrics."""

    group_target_share: Dict[str, float] = field(default_factory=dict)
    fairness_weight: float = 0.05


@dataclass
class OpsConfig:
    """Operational penalty configuration."""

    nurse_ratio_target: float = 0.25
    transfer_risk_weight: float = 0.05
    fairness: FairnessConfig = field(default_factory=FairnessConfig)


@dataclass
class BanditConfig:
    """Bandit parameters and candidate weight vectors.

    Weight tuples are (w_utility, w_pcr, w_coco, w_ops).
    Families are designed to be behaviourally distinct so the bandit
    can meaningfully adapt to regime shifts.
    """

    W: int = 8
    beta: float = 0.75
    regimes: Tuple[float, float, float] = (0.6, 0.8, 0.95)
    lr_schedule: str = "decay"
    lr_init: float = 1.25
    lr_decay: float = 0.997
    # Simplified reward weights (6 core signals)
    reward_deaths_weight: float = 2.0
    reward_timely_weight: float = 1.8
    reward_wait_weight: float = 1.0
    reward_overtime_weight: float = 0.35
    reward_backlog_weight: float = 0.70
    switch_penalty_weight: float = 0.08
    stickiness_bonus: float = 0.35
    empirical_reward_weight: float = 0.55
    warm_start_strength: float = 0.35
    warm_start_weights: Optional[List[Tuple[float, float, float, float]]] = field(
        default_factory=lambda: [
            (1.0, 0.15, 0.15, 0.15),
            (0.6, 0.4, 0.5, 0.15),
            (0.3, 0.2, 1.0, 0.1),
        ]
    )
    regime_hints: Dict[str, List[int]] = field(
        default_factory=lambda: {
            "light": [0, 1, 5],
            "moderate": [0, 1, 2, 5],
            "heavy": [1, 2, 3, 4],
            "crisis": [2, 3, 4],
        }
    )
    weight_library: List[Tuple[float, float, float, float]] = field(
        default_factory=lambda: [
            (1.0, 0.15, 0.15, 0.15),   # 0: utility-dominant
            (0.6, 0.4,  0.5,  0.15),   # 1: balanced
            (0.3, 0.2,  1.0,  0.10),   # 2: COCO/throughput-dominant
            (0.3, 1.0,  0.2,  0.10),   # 3: PCR/crisis-dominant
            (0.2, 0.7,  0.7,  0.10),   # 4: crisis + throughput
            (0.7, 0.3,  0.6,  0.12),   # 5: utility + COCO blend
        ]
    )


@dataclass
class CalibrationConfig:
    """Configuration for MIMIC-III calibrated simulation."""

    enabled: bool = False
    profile_json_path: Optional[str] = None
