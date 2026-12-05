from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

# Exempt critical patients from the LOS-driven COCO cost (f3). Critical patients
# have the LONGEST predicted LOS, so a COCO cost (∝ LOS) de-prioritises exactly
# the patients CS-4h cares about; exempting them is the validated default (CS-4h
# 0.172->0.178, critical backlog -36%). Set PCR_COCO_EXEMPT_CRITICAL=0 to revert.
_COCO_EXEMPT_CRITICAL = os.environ.get("PCR_COCO_EXEMPT_CRITICAL", "1") == "1"

# How predicted LOS enters the CRITICAL-patient score. A pure COCO *penalty* on
# criticals hurts CS-4h (it delays the longest-LOS = sickest patients), and is
# monotone, so scaling it can't beat full exemption. Instead route LOS through a
# VALUE-aware channel so it modulates prioritisation among criticals rather than
# penalising them:
#   exempt   : f3=0 for criticals (LOS ignored)                     [safe baseline]
#   turnover : f3 = w * COCO (mild short-LOS preference)            [penalty, scaled]
#   mbph     : f3=0, add bonus  w * deaths_benefit / LOS_days       [value-per-bed-hour]
#   full     : standard COCO penalty (original, harmful)
_CRIT_LOS_MODE = os.environ.get("PCR_COCO_CRIT_LOS_MODE", "exempt" if _COCO_EXEMPT_CRITICAL else "full")  # default exempt (validated)
_CRIT_LOS_W = float(os.environ.get("PCR_COCO_CRIT_LOS_W", "0.5"))
# Multiply the LOS-driven COCO cost for NON-critical patients (1.0 = unchanged).
_NONCRIT_COCO_BOOST = float(os.environ.get("PCR_COCO_NONCRIT_BOOST", "1.0"))

from .config import PCRThresholds, ShadowPriceConfig, OpsConfig
from .data_schemas import AcuityTier, ICUState, Patient, Resource
from .models import LOSModel, MortalityModel
from .models import predict_los_for_assignment


@dataclass
class ScoreModels:
    """Bundle of models needed for scoring."""

    mort: MortalityModel
    los: LOSModel


@dataclass
class Prices:
    """Shadow price state by unit."""

    pi_by_unit: Dict[str, float]


@dataclass
class ScoreThresholds:
    """Wrapper around PCR thresholds for clarity in score function."""

    tau_mort: float
    theta: float
    alpha: float
    w_pcr: float


def compute_delay(p: Patient, r: Resource, state: ICUState) -> float:
    """Compute transport/readiness delay in minutes.

    Placeholder heuristic: grows with occupancy and queue depth; slightly reduced if
    resource unit matches expected diagnosis-unit affinity.
    """

    occ = float(np.clip(state.occupancy_avg(), 0.0, 1.5))
    # Increased base delay to stress PCR activation
    base_min = 40.0 + 80.0 * occ + 6.0 * float(state.queue_depth)
    if ("neuro" in p.diagnosis.lower()) and ("neuro" in r.unit.lower()):
        base_min *= 0.9
    return max(0.0, base_min)


def clinical_utility(m_base: float, m_treat: float, w_sev: float) -> float:
    """Deaths averted proxy: (baseline - treated) * severity weight.

    Returns non-negative float.
    """

    du = max(0.0, m_base - m_treat) * max(0.0, w_sev)
    return du


def breach_probability_from_quantiles(
    mort_q: Dict[float, float], tau: float
) -> float:
    """Approximate P(mort > tau) from upper quantiles by piecewise linear tail.

    Uses available quantiles (e.g., 0.85 and 0.95) to interpolate tail mass above tau.
    """

    # Sort quantiles ascending
    items = sorted(mort_q.items(), key=lambda kv: kv[0])
    # If tau below smallest quantile value, most of the distribution lies above tau.
    # Return 1.0 to reflect near-certain breach under this approximation.
    if tau <= items[0][1]:
        return 1.0
    # If above largest, tail mass is near zero
    if tau >= items[-1][1]:
        return 0.0
    # Find interval
    for (q1, v1), (q2, v2) in zip(items[:-1], items[1:]):
        if v1 <= tau <= v2 and v2 > v1:
            # Linear interpolation of CDF
            t = (tau - v1) / (v2 - v1)
            cdf_tau = q1 * (1 - t) + q2 * t
            return max(0.0, 1.0 - cdf_tau)
    return 0.0


def pcr_penalty(
    mort_quantiles: Dict[float, float],
    tau: float,
    alpha: float,
    active: bool,
    w_pcr: float,
    severity_score: float,
    delay_min: float,
) -> float:
    """Compute PCR penalty using tail CVaR when active.

    The penalty scales the CVaR exceedance above the breach threshold into an
    operational priority score so it can compete with LOS-based opportunity cost.
    """

    if not active:
        return 0.0
    # Approximate CVaR as average of values above alpha-quantile up to max quantile provided
    items = sorted(mort_quantiles.items(), key=lambda kv: kv[0])
    # If alpha below min q, use max provided as conservative CVaR
    tail_vals = [v for q, v in items if q >= alpha]
    if not tail_vals:
        tail_vals = [items[-1][1]]
    cvar = float(np.mean(tail_vals))
    exceedance = max(0.0, cvar - float(tau))
    urgency_scale = 1.0 + 2.0 * float(np.clip(severity_score, 0.0, 1.0)) + min(2.0, delay_min / 120.0)
    return w_pcr * 24.0 * exceedance * urgency_scale


def ewma_shadow_price(prev: float, signal: float, gamma: float) -> float:
    """EWMA update for shadow price signal."""

    return float((1 - gamma) * prev + gamma * signal)


def coco_cost(pi_h: float, resilience: float, los_mean: float) -> float:
    """Capacity opportunity cost proportional to shadow price, resilience, and LOS."""

    return max(0.0, float(pi_h) * max(0.0, float(resilience)) * max(0.0, float(los_mean)))


def ops_penalty(
    p: Patient,
    r: Resource,
    state: ICUState,
    nurse_ratio_target: float,
    fairness_cfg: "OpsConfig | None | object",
) -> float:
    """Operational penalty combining nurse ratio, fairness, and transfer risk proxies.

    - Nurse ratio penalty grows if occupancy exceeds target (proxy).
    - Fairness penalty small positive value if group-level target undershoot is suspected.
    - Transfer risk: penalty if unit mismatch with diagnosis category.
    """

    occ = state.occupancy_avg()
    nurse_pen = max(0.0, occ - nurse_ratio_target)

    transfer_pen = 0.0
    dx = p.diagnosis.lower()
    unit = r.unit.lower()
    # Phenotype-aware unit affinity
    if dx in ("respiratory_failure",) and "micu" not in unit:
        transfer_pen = 0.05
    elif dx in ("renal_failure",) and "sicu" not in unit:
        transfer_pen = 0.05
    elif "neuro" in dx and "neuro" not in unit:
        transfer_pen = 0.05

    fairness_pen = 0.0
    if isinstance(fairness_cfg, OpsConfig) or hasattr(fairness_cfg, "fairness"):
        # Very light-touch fairness proxy: penalize if group is known and occupancy high
        if getattr(p, "group", None):
            fairness_weight = getattr(
                getattr(fairness_cfg, "fairness", fairness_cfg), "fairness_weight", 0.05
            )
            fairness_pen = fairness_weight * (occ - 0.5) if occ > 0.5 else 0.0

    return float(nurse_pen + transfer_pen + fairness_pen)


def adaptive_pcr_context_bonus(
    active: bool,
    weights: Tuple[float, float, float, float],
    p_breach: float,
    delta_u: float,
    los_mean: float,
    critical_pressure: float,
    pcr_backlog: float,
    queue_depth: float,
    queue_wait_hours: float,
    arrival_ratio: float = 1.0,
    queue_growth: float = 0.0,
    resource_fraction: float = 1.0,
    los_multiplier: float = 1.0,
) -> float:
    """Additional urgency bonus used only by the proposed adaptive policy."""

    if not active:
        return 0.0
    w1, w2, w3, _ = weights
    capacity_shock = min(1.25, max(0.0, 1.0 - float(resource_fraction)) * 2.5)
    los_stretch = min(1.25, max(0.0, float(los_multiplier) - 1.0) * 1.6)
    surge = max(0.0, float(arrival_ratio) - 1.0)
    wait_hours = max(0.0, float(queue_wait_hours))
    near_deadline_2h = max(0.0, 1.0 - abs(wait_hours - 2.0) / 1.5)
    near_deadline_4h = max(0.0, 1.0 - abs(wait_hours - 4.0) / 2.0)
    overdue_drag = min(2.0, max(0.0, wait_hours - 6.0) / 3.0)
    shock_strength = min(
        3.0,
        0.70 * capacity_shock
        + 0.60 * los_stretch
        + 0.45 * surge
        + 0.10 * min(4.0, float(queue_growth)),
    )
    timeliness_pressure = min(
        3.0,
        1.30 * near_deadline_2h
        + 0.95 * near_deadline_4h
        + 0.25 * min(2.0, wait_hours),
    )
    backlog_pressure = min(
        2.4,
        0.12 * float(pcr_backlog) + 0.04 * float(queue_depth),
    )
    los_efficiency = float(np.clip(30.0 / max(12.0, 12.0 + float(los_mean)), 0.35, 1.25))
    urgency = min(
        5.2,
        float(critical_pressure)
        + 0.08 * float(pcr_backlog)
        + 0.05 * float(queue_depth)
        + 0.14 * min(4.0, wait_hours)
        + 0.20 * surge
        + 0.12 * min(4.0, float(queue_growth))
        + 0.32 * capacity_shock
        + 0.25 * los_stretch,
    )
    return float(
        urgency * (1.35 + 1.05 * w2 + 0.35 * w1 - 0.08 * w3)
        + 0.55 * p_breach
        + 0.75 * float(delta_u)
        + 0.35 * float(delta_u) * max(0.0, p_breach - 0.5)
        + 1.35 * near_deadline_2h
        + 0.85 * near_deadline_4h
        - 0.45 * overdue_drag
        + shock_strength
        * (0.75 + 0.24 * w2 + 0.28 * w3)
        * (0.65 * timeliness_pressure + 0.35 * backlog_pressure)
        * (0.45 + 0.65 * los_efficiency)
    )


def adaptive_shock_guard_adjustment(
    is_critical: bool,
    los_mean: float,
    delta_u: float,
    queue_wait_hours: float,
    critical_pressure: float,
    pcr_backlog: float,
    queue_depth: float,
    arrival_ratio: float = 1.0,
    queue_growth: float = 0.0,
    resource_fraction: float = 1.0,
    los_multiplier: float = 1.0,
) -> Tuple[float, float, float]:
    """Return (timeliness bonus, deadline bonus, occupancy guard penalty)."""

    wait_hours = max(0.0, float(queue_wait_hours))
    capacity_shock = min(1.25, max(0.0, 1.0 - float(resource_fraction)) * 2.5)
    los_stretch = min(1.25, max(0.0, float(los_multiplier) - 1.0) * 1.6)
    surge = max(0.0, float(arrival_ratio) - 1.0)
    shock_strength = min(
        3.0,
        0.92 * capacity_shock
        + 0.80 * los_stretch
        + 0.55 * surge
        + 0.10 * min(4.0, float(queue_growth)),
    )
    near_2h = max(0.0, 1.0 - abs(wait_hours - 2.0) / 1.2)
    near_4h = max(0.0, 1.0 - abs(wait_hours - 4.0) / 1.8)
    over_2h = max(0.0, min(2.5, (wait_hours - 2.0) / 2.0))
    over_4h = max(0.0, min(2.0, (wait_hours - 4.0) / 2.5))
    over_6h = max(0.0, min(2.0, (wait_hours - 6.0) / 2.0))
    timeliness_urgency = min(
        4.8,
        1.55 * near_2h
        + 1.10 * near_4h
        + 0.56 * over_2h
        + 0.42 * over_4h
        + 0.78 * over_6h
        + 0.30 * float(critical_pressure)
        + 0.05 * float(pcr_backlog)
        + 0.035 * float(queue_depth),
    )
    los_excess = max(0.0, float(los_mean) - 24.0) / 24.0
    occupancy_guard_penalty = (
        (0.42 + 1.15 * shock_strength + 0.28 * max(0.0, float(queue_growth)))
        * (0.42 if is_critical else 1.0)
        * los_excess
    )
    if not is_critical:
        return 0.0, 0.0, float(occupancy_guard_penalty)
    deadline_overrun_bonus = (
        (0.80 + 1.80 * shock_strength)
        * (0.70 * over_2h + 1.20 * over_4h + 1.90 * over_6h)
        * (
            0.62
            + 0.30 * float(np.clip(critical_pressure, 0.0, 1.5))
            + 0.05 * float(min(12.0, pcr_backlog))
        )
    )
    timeliness_bonus = (
        (1.05 + 1.25 * shock_strength)
        * timeliness_urgency
        * (0.55 + 0.45 * np.clip(24.0 / max(12.0, 12.0 + float(los_mean)), 0.35, 1.25))
        + 0.28 * float(delta_u)
    )
    return float(timeliness_bonus), float(deadline_overrun_bonus), float(
        occupancy_guard_penalty
    )


def mbph(delta_u: float, los_mean: float, eps: float = 1e-3) -> float:
    """Bang-per-bed-hour feature: utility per LOS hour (clipped to avoid div-by-zero)."""

    return float(delta_u / max(eps, los_mean))


def score_S(
    p: Patient,
    r: Resource,
    state: ICUState,
    weights: Tuple[float, float, float, float],
    thresholds: ScoreThresholds,
    models: ScoreModels,
    prices: Prices,
    cfg: OpsConfig,
    adaptive_context: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Compute the final scalar score and component breakdown for (i,j).

    Returns:
        score: scalar (lower is better) to be minimized in assignment.
        components: mapping with f1..f4 and MBPH for diagnostics.
    """

    # (C) attribution probe: optionally disable the adaptive-context bundle
    # (queue-stress/aging priority boost + deadline PCR/COCO modulation) that
    # only the adaptive branch receives, to isolate its contribution.
    if adaptive_context is not None and os.environ.get("PCR_NO_ADAPTIVE_CTX", "0") == "1":
        adaptive_context = None

    delay_min = compute_delay(p, r, state)
    m_base = models.mort.predict_baseline(p)
    m_treat = models.mort.predict_treated(p, delay_min)
    m_q = models.mort.predict_quantiles(p, delay_min, qs=(0.85, 0.95))

    w_sev = max(0.1, p.severity_score)  # ensure some weight
    du = clinical_utility(m_base, m_treat, w_sev)

    p_breach = breach_probability_from_quantiles(m_q, thresholds.tau_mort)
    active = (p.acuity_tier == AcuityTier.critical) and (p_breach >= thresholds.theta)
    f2 = -pcr_penalty(
        m_q,
        thresholds.tau_mort,
        thresholds.alpha,
        active,
        thresholds.w_pcr,
        p.severity_score,
        delay_min,
    )

    los_info = predict_los_for_assignment(p, r, default_model=models.los, quantiles=(0.5, 0.9), for_scoring=True)
    los_mean = float(los_info["los_mean"])
    pi_h = prices.pi_by_unit.get(r.unit, 1.0)
    f3 = coco_cost(pi_h, r.resilience_rank, los_mean)
    # Read acuity-COCO knobs at runtime so per-config sweeps (e.g. P3 sensitivity)
    # take effect inside already-imported worker processes.
    _exempt = os.environ.get("PCR_COCO_EXEMPT_CRITICAL", "1") == "1"
    _crit_los_mode = os.environ.get("PCR_COCO_CRIT_LOS_MODE", "exempt" if _exempt else "full")
    _crit_los_w = float(os.environ.get("PCR_COCO_CRIT_LOS_W", "0.5"))
    _noncrit_boost = float(os.environ.get("PCR_COCO_NONCRIT_BOOST", "1.0"))
    if _noncrit_boost != 1.0 and p.acuity_tier != AcuityTier.critical:
        # Strengthen the LOS-based turnover signal where it's SAFE (non-criticals):
        # lets the predicted LOS capture more of the achievable throughput benefit
        # without touching critical timeliness (criticals are exempt below).
        f3 *= _noncrit_boost
    crit_los_bonus = 0.0  # value-per-bed-hour reward for criticals (mbph mode); applied to score below
    if p.acuity_tier == AcuityTier.critical and _crit_los_mode != "full":
        if _crit_los_mode == "exempt":
            f3 = 0.0
        elif _crit_los_mode == "turnover":
            f3 = _crit_los_w * f3  # mild short-LOS preference (scaled penalty)
        elif _crit_los_mode == "mbph":
            # Reward saving the most life per bed-hour: prioritise high-benefit,
            # short-LOS criticals (faster bed cycling -> more criticals in 4h)
            # WITHOUT penalising high-benefit long-LOS ones (they keep high du).
            f3 = 0.0
            crit_los_bonus = _crit_los_w * (du / max(0.25, los_mean / 24.0))
    adaptive_coco_scale = 1.0
    adaptive_pcr_scale = 1.0
    deadline_coco_suppress = 1.0
    deadline_pcr_boost = 1.0
    peak_deadline_bonus = 0.0
    peak_phase_active = 0.0
    if adaptive_context:
        wait_hours = max(0.0, float(adaptive_context.get("queue_wait_hours", 0.0)))
        capacity_shock = min(
            1.25, max(0.0, 1.0 - float(adaptive_context.get("resource_fraction", 1.0))) * 2.5
        )
        los_stretch = min(
            1.25, max(0.0, float(adaptive_context.get("los_multiplier", 1.0)) - 1.0) * 1.6
        )
        arrival_surge = max(0.0, float(adaptive_context.get("arrival_ratio", 1.0)) - 1.0)
        critical_pressure = float(adaptive_context.get("critical_pressure", 0.0))
        # Light modulation — bandit weights are the primary control lever
        adaptive_coco_scale = 1.0 + 0.30 * capacity_shock + 0.20 * los_stretch + 0.08 * arrival_surge
        adaptive_pcr_scale = float(np.clip(
            1.0 - 0.15 * capacity_shock - 0.10 * los_stretch + 0.10 * critical_pressure,
            0.65, 1.15,
        ))
        f2 *= adaptive_pcr_scale
        f3 *= adaptive_coco_scale
        if p.acuity_tier == AcuityTier.critical:
            deadline_urgency = min(2.0, 0.25 * max(0.0, wait_hours - 1.5) + 0.50 * max(0.0, wait_hours - 3.0))
            deadline_pcr_boost = 1.0 + 0.35 * deadline_urgency
            deadline_coco_suppress = float(np.clip(1.0 - 0.20 * deadline_urgency, 0.40, 1.0))
            f2 *= deadline_pcr_boost
            f3 *= deadline_coco_suppress

    f4 = ops_penalty(p, r, state, cfg.nurse_ratio_target, cfg)

    f1 = -du
    w1, w2, w3, w4 = weights
    score = float(w1 * f1 + w2 * f2 + w3 * f3 + w4 * f4)
    score -= crit_los_bonus  # mbph mode: LOS-aware critical prioritisation (0 otherwise)
    adaptive_bonus = 0.0
    timeliness_bonus = 0.0
    deadline_overrun_bonus = 0.0
    occupancy_guard_penalty = 0.0
    if adaptive_context:
        # Lightweight critical-urgency bonus — does NOT override bandit weights
        if active:
            crit_press = float(adaptive_context.get("critical_pressure", 0.0))
            wait_h = max(0.0, float(adaptive_context.get("queue_wait_hours", 0.0)))
            adaptive_bonus = (
                0.6 * crit_press
                + 0.3 * p_breach
                + 0.2 * du
                + 0.15 * min(2.0, wait_h)
            )
        # Occupancy guard for long-stay non-critical patients
        if p.acuity_tier != AcuityTier.critical:
            los_excess = max(0.0, los_mean - 24.0) / 24.0
            occupancy_guard_penalty = 0.3 * los_excess
        score += occupancy_guard_penalty
        score -= adaptive_bonus

    components = {
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "f4": f4,
        "adaptive_bonus": adaptive_bonus,
        "timeliness_bonus": timeliness_bonus,
        "deadline_overrun_bonus": deadline_overrun_bonus,
        "occupancy_guard_penalty": occupancy_guard_penalty,
        "peak_deadline_bonus": peak_deadline_bonus,
        "peak_phase_active": peak_phase_active,
        "adaptive_coco_scale": adaptive_coco_scale,
        "adaptive_pcr_scale": adaptive_pcr_scale,
        "deadline_coco_suppress": deadline_coco_suppress,
        "deadline_pcr_boost": deadline_pcr_boost,
        "MBPH": mbph(du, los_mean),
        "los_mean": los_mean,
        "du": du,
        "delay_min": delay_min,
        "m_base": m_base,
        "m_treat": m_treat,
        "p_breach": p_breach,
        "active_pcr": 1.0 if active else 0.0,
    }
    return score, components
