from __future__ import annotations

from typing import Tuple

import numpy as np

from .config import OpsConfig
from .data_schemas import ICUState, Patient, Resource, AcuityTier
from .models import LOSModel, MortalityModel, predict_los_for_assignment
from .scoring import (
    ScoreModels, Prices, ScoreThresholds,
    compute_delay, clinical_utility, mbph, score_S,
    breach_probability_from_quantiles, coco_cost,
)


def utility_only_cost(
    p: Patient,
    r: Resource,
    state: ICUState,
    models: ScoreModels,
    prices: Prices,
    thr: ScoreThresholds,
    ops_cfg: OpsConfig,
) -> float:
    """Utility-only baseline cost (minimize): f1 = -ΔU.

    Ignores PCR and COCO; focuses solely on clinical deaths-averted proxy.
    """
    delay_min = compute_delay(p, r, state)
    m_base = models.mort.predict_baseline(p)
    m_treat = models.mort.predict_treated(p, delay_min)
    w_sev = max(0.1, p.severity_score)
    du = clinical_utility(m_base, m_treat, w_sev)
    return float(-du)


def mbph_cost(
    p: Patient,
    r: Resource,
    state: ICUState,
    models: ScoreModels,
    prices: Prices,
    thr: ScoreThresholds,
    ops_cfg: OpsConfig,
) -> float:
    """MBPH baseline cost: negative bang-per-bed-hour to maximize MBPH.
    Lower cost means higher MBPH.
    """
    delay_min = compute_delay(p, r, state)
    m_base = models.mort.predict_baseline(p)
    m_treat = models.mort.predict_treated(p, delay_min)
    w_sev = max(0.1, p.severity_score)
    du = clinical_utility(m_base, m_treat, w_sev)
    los_mean = float(predict_los_for_assignment(p, r, default_model=models.los, for_scoring=True)["los_mean"])
    return float(-mbph(du, los_mean))


def shortest_los_cost(
    p: Patient,
    r: Resource,
    state: ICUState,
    models: ScoreModels,
    prices: Prices,
    thr: ScoreThresholds,
    ops_cfg: OpsConfig,
) -> float:
    """Shortest processing time (SPT) baseline: cost is expected LOS.
    Encourages throughput and lower occupancy burden.
    """
    return float(predict_los_for_assignment(p, r, default_model=models.los, for_scoring=True)["los_mean"])


def acuity_fcfs_cost(
    p: Patient,
    r: Resource,
    state: ICUState,
    models: ScoreModels,
    prices: Prices,
    thr: ScoreThresholds,
    ops_cfg: OpsConfig,
    arrival_time: int,
) -> float:
    """Acuity-first, then FCFS baseline cost.

    Cost combines tier priority and arrival time; lower cost means higher priority.
    Tie-break by expected LOS to prefer shorter stays.
    """
    tier_priority = {
        AcuityTier.critical: 0.0,
        AcuityTier.serious: 1.0,
        AcuityTier.stable: 2.0,
    }[p.acuity_tier]
    los = float(predict_los_for_assignment(p, r, default_model=models.los, for_scoring=True)["los_mean"])
    return float(tier_priority + 0.01 * float(arrival_time) + 0.001 * los)


def fixed_weights_cost(
    p: Patient,
    r: Resource,
    state: ICUState,
    models: ScoreModels,
    prices: Prices,
    thr: ScoreThresholds,
    ops_cfg: OpsConfig,
    weights: tuple = (1.0, 0.3, 0.5, 0.2),
) -> float:
    """Fixed-weight baseline: uses score_S with static weights (no bandit).

    This is the grid-search baseline — caller sweeps over weight vectors
    and picks the best static weights.
    """
    s, _ = score_S(p, r, state, weights, thr, models, prices, ops_cfg)
    return float(s)


def dynamic_priority_cost(
    p: Patient,
    r: Resource,
    state: ICUState,
    models: ScoreModels,
    prices: Prices,
    thr: ScoreThresholds,
    ops_cfg: OpsConfig,
) -> float:
    """Dynamic-priority baseline (P2): hand-crafted time-varying weights that
    raise critical protection and suppress the LOS opportunity cost as
    congestion rises. Adaptive but rule-based (no learning) --- a stronger
    comparator than the static Fixed-Weights baseline.
    """
    load = float(np.clip(state.occupancy_avg(), 0.0, 1.3))
    qd = float(np.clip(getattr(state, "queue_depth", 0.0) / 20.0, 0.0, 1.0))
    h = float(np.clip((load - 0.6) / 0.5, 0.0, 1.0))
    h = min(1.0, h + 0.3 * qd)
    w1 = 1.0
    w2 = 0.3 + 1.2 * h           # critical protection ramps with congestion
    w3 = 0.5 * (1.0 - 0.7 * h)   # LOS opportunity cost shrinks under overload
    w4 = 0.2
    s, _ = score_S(p, r, state, (w1, w2, w3, w4), thr, models, prices, ops_cfg)
    return float(s)


def pcr_first_coco_cost(
    p: Patient,
    r: Resource,
    state: ICUState,
    models: ScoreModels,
    prices: Prices,
    thr: ScoreThresholds,
    ops_cfg: OpsConfig,
) -> float:
    """Heuristic multi-objective: PCR-first, then COCO tie-break.

    If the patient is critical and breach probability is high, prioritize
    by f2 (PCR penalty). Otherwise, use COCO opportunity cost as primary.
    """
    delay_min = compute_delay(p, r, state)
    m_base = models.mort.predict_baseline(p)
    m_treat = models.mort.predict_treated(p, delay_min)
    m_q = models.mort.predict_quantiles(p, delay_min, qs=(0.85, 0.95))
    w_sev = max(0.1, p.severity_score)
    du = clinical_utility(m_base, m_treat, w_sev)
    p_breach = breach_probability_from_quantiles(m_q, thr.tau_mort)

    # PCR penalty for critical patients near breach
    if p.acuity_tier == AcuityTier.critical and p_breach >= thr.theta:
        # Lexicographic: PCR dominates
        pcr_term = 10.0 * p_breach
    else:
        pcr_term = 0.0

    # COCO opportunity cost
    los_mean = float(predict_los_for_assignment(p, r, default_model=models.los, for_scoring=True)["los_mean"])
    pi_h = prices.pi_by_unit.get(r.unit, 1.0)
    coco_term = coco_cost(pi_h, r.resilience_rank, los_mean)

    return float(-du - pcr_term + 0.1 * coco_term)
