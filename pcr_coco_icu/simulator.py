from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from typing import Any, Deque, Dict, List, Optional, Tuple

import json
import math
import os
import numpy as np

# LOS-aware critical turnover bonus weight (applied to the post-normalization
# mixed_score for critical patients): rewards shorter predicted LOS so beds cycle
# faster -> more criticals served within their 4h window. 0 = off (default).
_CRIT_TURNOVER_W = float(os.environ.get("PCR_COCO_CRIT_TURNOVER_W", "0"))

# P4-B: in-process per-critical-patient outcome log (age, gender, within_4h, wait).
# Populated only when PCR_LOG_PATIENT_OUTCOMES=1; the runner clears/reads it.
_PATIENT_LOG: list = []

from .bandit import PCRCocoBandit, regime_from_occupancy
from .config import BanditConfig, CalibrationConfig, PCRThresholds, ShadowPriceConfig, OpsConfig
from .data_schemas import AcuityTier, ICUState, Patient, Resource, ResourceType
from .logging_utils import JSONLogger
from .models import (
    CalibratedLOSModel,
    CalibratedMortalityModel,
    DummyLOSModel,
    DummyMortalityModel,
    LOSModel,
    MortalityModel,
)
from .optimization import adaptive_K, assign_microbatch, prune_candidates
from .scoring import Prices, ScoreModels, ScoreThresholds, compute_delay, score_S, ewma_shadow_price
from . import baselines as bl


@dataclass
class ActiveAssignment:
    """Tracks an active patient-resource assignment."""

    pid: str
    rid: str
    unit: str
    remaining_los: float  # hours remaining


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _normalize_cost_series(values: List[float]) -> List[float]:
    """Normalize one scorer's costs within a decision tick before score blending."""

    if not values:
        return []
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std <= 1e-8:
        return [0.0 for _ in values]
    return [float((v - mean) / std) for v in arr]


def _synthesize_clinical_features(
    rng: np.random.Generator,
    severity: float,
    acuity: AcuityTier,
    diagnosis: str,
    *,
    age: float | None = None,
    gender_numeric: float | None = None,
    ethnicity_numeric: float | None = None,
) -> Dict[str, float]:
    """Generate coarse physiologic surrogates for external LOS inference.

    The simulator otherwise provides only minimal demographic fields. External
    LOS models trained on ICU EHRs require richer feature coverage, so we
    synthesize a small, severity-aware vital/lab profile anchored to diagnosis.
    """

    sev = float(np.clip(severity, 0.0, 1.0))
    acuity_bonus = {
        AcuityTier.critical: 1.0,
        AcuityTier.serious: 0.45,
        AcuityTier.stable: 0.0,
    }[acuity]
    dx = diagnosis.lower()
    is_sepsis = "sepsis" in dx
    is_neuro = "neuro" in dx
    is_postop = "post" in dx
    is_resp = "pneumonia" in dx or "resp" in dx

    if age is None:
        age = float(np.clip(rng.normal(63.0, 17.0), 18.0, 100.0))
    if gender_numeric is None:
        gender_numeric = 1.0 if rng.uniform() < 0.56 else 0.0
    if ethnicity_numeric is None:
        ethnicity_numeric = float(rng.integers(0, 4))

    heartrate = np.clip(
        72.0 + 42.0 * sev + 14.0 * acuity_bonus + 8.0 * is_sepsis + 5.0 * is_resp + rng.normal(0.0, 7.5),
        45.0,
        180.0,
    )
    resprate = np.clip(
        14.0 + 13.0 * sev + 4.0 * acuity_bonus + 3.0 * is_resp + 2.0 * is_sepsis + rng.normal(0.0, 3.0),
        8.0,
        42.0,
    )
    sysbp = np.clip(
        132.0 - 34.0 * sev - 10.0 * acuity_bonus - 8.0 * is_sepsis + 6.0 * is_postop + rng.normal(0.0, 9.0),
        70.0,
        190.0,
    )
    diasbp = np.clip(
        78.0 - 17.0 * sev - 5.0 * acuity_bonus - 3.0 * is_sepsis + rng.normal(0.0, 6.0),
        35.0,
        115.0,
    )
    meanbp = np.clip((sysbp + 2.0 * diasbp) / 3.0, 45.0, 140.0)
    spo2 = np.clip(
        98.0 - 6.0 * sev - 2.0 * acuity_bonus - 3.0 * is_resp - 1.5 * is_sepsis + rng.normal(0.0, 1.5),
        70.0,
        100.0,
    )
    tempc = np.clip(
        36.8 + 1.2 * is_sepsis + 0.6 * is_resp - 0.2 * is_postop + 0.2 * sev + rng.normal(0.0, 0.45),
        34.0,
        41.5,
    )
    glucose = np.clip(
        102.0 + 75.0 * sev + 18.0 * is_sepsis + 12.0 * is_postop + rng.normal(0.0, 22.0),
        60.0,
        420.0,
    )
    hemoglobin = np.clip(
        13.3 - 2.5 * sev - 0.6 * is_sepsis - 0.4 * is_postop + rng.normal(0.0, 1.0),
        6.0,
        18.0,
    )
    potassium = np.clip(
        4.0 + 0.45 * sev + 0.15 * is_sepsis + rng.normal(0.0, 0.25),
        2.5,
        7.0,
    )
    sodium = np.clip(
        139.0 - 3.0 * sev + 1.8 * is_neuro - 0.8 * is_sepsis + rng.normal(0.0, 2.0),
        120.0,
        155.0,
    )

    return {
        "age": float(age),
        "gender_numeric": float(gender_numeric),
        "ethnicity_numeric": float(ethnicity_numeric),
        "heartrate": float(heartrate),
        "heart_rate": float(heartrate),
        "resprate": float(resprate),
        "resp_rate": float(resprate),
        "sysbp": float(sysbp),
        "diasbp": float(diasbp),
        "meanbp": float(meanbp),
        "map": float(meanbp),
        "spo2": float(spo2),
        "tempc": float(tempc),
        "glucose": float(glucose),
        "hemoglobin": float(hemoglobin),
        "potassium": float(potassium),
        "sodium": float(sodium),
    }


def synthetic_patients(n: int, seed: int = 42, start_id: int = 0) -> List[Patient]:
    """Generate synthetic patients with deterministic RNG.

    Args:
        n: Number of patients to generate.
        seed: Random seed for generation.
        start_id: Starting ID offset for patient IDs.

    Returns:
        List of synthetic Patient instances.
    """
    rng = _rng(seed)
    out: List[Patient] = []
    for i in range(n):
        sev = float(rng.uniform(0.1, 0.95))
        u = rng.uniform()
        if u < 0.2:
            tier = AcuityTier.critical
        elif u < 0.7:
            tier = AcuityTier.serious
        else:
            tier = AcuityTier.stable
        dx = str(rng.choice(["pneumonia", "sepsis", "neuro_trauma", "post_op"]))
        grp = str(rng.choice(["A", "B", "C"])) if rng.uniform() < 0.7 else None
        # Add optional isolation feature
        iso_feat = {"isolation": 1.0} if rng.uniform() < 0.15 else {}
        iso_feat.update(_synthesize_clinical_features(rng, sev, tier, dx))
        out.append(
            Patient(
                pid=f"P{start_id + i}",
                acuity_tier=tier,
                severity_score=sev,
                diagnosis=dx,
                features=iso_feat,
                group=grp,
            )
        )
    return out


def synthetic_resources(seed: int = 99) -> List[Resource]:
    rng = _rng(seed)
    units = ["MICU", "SICU", "NeuroICU"]
    out: List[Resource] = []
    rid = 0
    for u in units:
        for _ in range(4):
            v = rng.uniform()
            if v < 0.5:
                rtype = ResourceType.icu_bed
            elif v < 0.8:
                rtype = ResourceType.vent
            else:
                rtype = ResourceType.crrt
            res_rank = float(rng.uniform(0.8, 1.5) if rtype != ResourceType.icu_bed else rng.uniform(0.6, 1.2))
            out.append(
                Resource(rid=f"R{rid}", rtype=rtype, unit=u, capability={"isolation": bool(rng.integers(0,2))}, resilience_rank=res_rank)
            )
            rid += 1
    return out


def _critical_queue_pressure(
    queue: Deque[Patient],
    arrival_time: Dict[str, int],
    now: int,
    head_size: int = 12,
) -> Tuple[float, float]:
    """Estimate PCR pressure from the queue head before assignment.

    Returns:
        critical_pressure: severity-weighted critical demand in [0, ~1.5]
        pcr_backlog: count-like backlog score for critical patients
    """
    head = list(queue)[:head_size]
    if not head:
        return 0.0, 0.0

    criticals = [p for p in head if p.acuity_tier == AcuityTier.critical]
    if not criticals:
        return 0.0, 0.0

    weighted = 0.0
    backlog = 0.0
    for patient in criticals:
        wait_hours = max(0.0, float(now - arrival_time.get(patient.pid, now)))
        weighted += patient.severity_score * (1.0 + min(2.0, wait_hours / 6.0))
        backlog += 1.0 + min(3.0, wait_hours / 4.0)

    critical_pressure = weighted / max(1.0, float(len(head)))
    return float(critical_pressure), float(backlog)


def _mean_positive(values: List[float]) -> float:
    positives = [float(v) for v in values if float(v) > 0.0]
    return float(np.mean(positives)) if positives else 0.0


def _schedule_metrics(
    timeseries: Dict[str, List[Any]],
    phase_names: List[str],
) -> Dict[str, float]:
    """Compute shift-sensitive metrics for non-stationary load schedules."""

    if not phase_names or not timeseries.get("hour"):
        return {}

    hours = len(timeseries["hour"])
    phases = phase_names[:hours]
    arrivals = timeseries.get("arrivals", [])
    waits = [float(v) for v in timeseries.get("served_critical_wait", [])]
    overtime = [float(v) for v in timeseries.get("overtime_tick", [])]
    queue_depth = [float(v) for v in timeseries.get("queue_depth", [])]
    assigned_crit = [float(v) for v in timeseries.get("served_critical_count", [])]
    critical_arrivals = [float(v) for v in timeseries.get("critical_arrivals_count", [])]
    served_within_2h = [
        float(v) for v in timeseries.get("critical_served_within_2h_count", [])
    ]
    served_within_4h = [
        float(v) for v in timeseries.get("critical_served_within_4h_count", [])
    ]
    critical_backlog = [float(v) for v in timeseries.get("pcr_backlog", [])]
    arrival_multipliers = [float(v) for v in timeseries.get("arrival_multiplier", [])]
    resource_fractions = [float(v) for v in timeseries.get("resource_fraction", [])]
    los_multipliers = [float(v) for v in timeseries.get("los_multiplier", [])]

    unique_phases: List[str] = []
    for name in phases:
        if not unique_phases or unique_phases[-1] != name:
            unique_phases.append(name)

    phase_to_idx: Dict[str, List[int]] = defaultdict(list)
    for idx, name in enumerate(phases):
        phase_to_idx[name].append(idx)

    phase_load = {
        name: float(np.mean([arrivals[i] for i in idxs])) if idxs and arrivals else 0.0
        for name, idxs in phase_to_idx.items()
    }
    peak_phase = max(phase_load.items(), key=lambda item: item[1])[0]
    peak_indices = phase_to_idx.get(peak_phase, [])

    peak_wait = _mean_positive([waits[i] for i in peak_indices]) if waits else 0.0
    peak_overtime = float(np.mean([overtime[i] for i in peak_indices])) if peak_indices else 0.0
    peak_overload_auc = float(np.sum([overtime[i] for i in peak_indices])) if peak_indices else 0.0
    peak_queue = float(np.mean([queue_depth[i] for i in peak_indices])) if peak_indices else 0.0
    peak_served_criticals = float(np.sum([assigned_crit[i] for i in peak_indices])) if peak_indices else 0.0
    peak_critical_arrivals = (
        float(np.sum([critical_arrivals[i] for i in peak_indices]))
        if peak_indices and critical_arrivals
        else 0.0
    )
    peak_cs_2h_rate = (
        float(np.sum([served_within_2h[i] for i in peak_indices])) / peak_critical_arrivals
        if peak_critical_arrivals > 0.0
        else 0.0
    )
    peak_cs_4h_rate = (
        float(np.sum([served_within_4h[i] for i in peak_indices])) / peak_critical_arrivals
        if peak_critical_arrivals > 0.0
        else 0.0
    )

    first_peak_idx = peak_indices[0] if peak_indices else 0
    post_shift_indices = list(range(first_peak_idx, hours))
    post_shift_wait = _mean_positive([waits[i] for i in post_shift_indices]) if waits else 0.0
    post_shift_overtime = (
        float(np.mean([overtime[i] for i in post_shift_indices])) if post_shift_indices else 0.0
    )
    post_shift_overload_auc = (
        float(np.sum([overtime[i] for i in post_shift_indices])) if post_shift_indices else 0.0
    )
    post_shift_critical_arrivals = (
        float(np.sum([critical_arrivals[i] for i in post_shift_indices]))
        if post_shift_indices and critical_arrivals
        else 0.0
    )
    post_shift_cs_2h_rate = (
        float(np.sum([served_within_2h[i] for i in post_shift_indices])) / post_shift_critical_arrivals
        if post_shift_critical_arrivals > 0.0
        else 0.0
    )
    post_shift_cs_4h_rate = (
        float(np.sum([served_within_4h[i] for i in post_shift_indices])) / post_shift_critical_arrivals
        if post_shift_critical_arrivals > 0.0
        else 0.0
    )

    recovery_indices: List[int] = []
    if len(unique_phases) >= 3:
        peak_block = unique_phases.index(peak_phase)
        for idx, name in enumerate(phases):
            if idx > first_peak_idx and LOAD_REGIMES.get(name, LOAD_REGIMES["moderate"]).arrival_multiplier < LOAD_REGIMES.get(peak_phase, LOAD_REGIMES["moderate"]).arrival_multiplier:
                recovery_indices.append(idx)
    recovery_wait = _mean_positive([waits[i] for i in recovery_indices]) if recovery_indices and waits else 0.0
    recovery_overload_auc = (
        float(np.sum([overtime[i] for i in recovery_indices])) if recovery_indices else 0.0
    )
    recovery_critical_arrivals = (
        float(np.sum([critical_arrivals[i] for i in recovery_indices]))
        if recovery_indices and critical_arrivals
        else 0.0
    )
    recovery_cs_2h_rate = (
        float(np.sum([served_within_2h[i] for i in recovery_indices])) / recovery_critical_arrivals
        if recovery_critical_arrivals > 0.0
        else 0.0
    )
    recovery_cs_4h_rate = (
        float(np.sum([served_within_4h[i] for i in recovery_indices])) / recovery_critical_arrivals
        if recovery_critical_arrivals > 0.0
        else 0.0
    )

    recovery_hours = 0.0
    if recovery_indices and queue_depth:
        baseline_window = queue_depth[:max(1, first_peak_idx)]
        target_queue = float(np.percentile(baseline_window, 75)) if baseline_window else 0.0
        recovery_start = recovery_indices[0]
        recovery_hours = float(len(recovery_indices))
        for idx in recovery_indices:
            if queue_depth[idx] <= target_queue + 1.0:
                recovery_hours = float(idx - recovery_start + 1)
                break

    critical_backlog_threshold = 3.0
    critical_backlog_hours = (
        float(sum(1 for idx in post_shift_indices if critical_backlog[idx] >= critical_backlog_threshold))
        if post_shift_indices and critical_backlog
        else 0.0
    )

    def _contiguous_blocks(mask: List[bool]) -> List[List[int]]:
        blocks: List[List[int]] = []
        current: List[int] = []
        for idx, active in enumerate(mask):
            if active:
                current.append(idx)
            elif current:
                blocks.append(current)
                current = []
        if current:
            blocks.append(current)
        return blocks

    def _block_wait(indices: List[int]) -> float:
        return _mean_positive([waits[i] for i in indices]) if waits else 0.0

    def _block_overload_auc(indices: List[int]) -> float:
        return float(np.sum([overtime[i] for i in indices])) if indices else 0.0

    def _block_cs_rate(indices: List[int], served_counts: List[float]) -> float:
        arrivals_sum = float(np.sum([critical_arrivals[i] for i in indices])) if critical_arrivals else 0.0
        if arrivals_sum <= 0.0:
            return 0.0
        return float(np.sum([served_counts[i] for i in indices])) / arrivals_sum

    shock_flags = []
    for idx in range(hours):
        arrival_shock = arrival_multipliers[idx] > 1.05 if idx < len(arrival_multipliers) else False
        capacity_shock = resource_fractions[idx] < 0.98 if idx < len(resource_fractions) else False
        los_shock = los_multipliers[idx] > 1.05 if idx < len(los_multipliers) else False
        shock_flags.append(bool(arrival_shock or capacity_shock or los_shock))

    shock_blocks = _contiguous_blocks(shock_flags)
    worst_shock_block: List[int] = []
    last_shock_block: List[int] = []
    if shock_blocks:
        worst_shock_block = max(shock_blocks, key=_block_overload_auc)
        last_shock_block = shock_blocks[-1]

    worst_shock_wait = _block_wait(worst_shock_block)
    worst_shock_overload_auc = _block_overload_auc(worst_shock_block)
    worst_shock_cs_2h_rate = _block_cs_rate(worst_shock_block, served_within_2h)
    worst_shock_cs_4h_rate = _block_cs_rate(worst_shock_block, served_within_4h)

    last_shock_wait = _block_wait(last_shock_block)
    last_shock_overload_auc = _block_overload_auc(last_shock_block)
    last_shock_cs_2h_rate = _block_cs_rate(last_shock_block, served_within_2h)
    last_shock_cs_4h_rate = _block_cs_rate(last_shock_block, served_within_4h)

    recovery_after_last_shock: List[int] = []
    if last_shock_block:
        last_end = last_shock_block[-1]
        for idx in range(last_end + 1, hours):
            if shock_flags[idx]:
                break
            recovery_after_last_shock.append(idx)
    late_recovery_wait = _block_wait(recovery_after_last_shock)
    late_recovery_overload_auc = _block_overload_auc(recovery_after_last_shock)
    late_recovery_cs_2h_rate = _block_cs_rate(recovery_after_last_shock, served_within_2h)
    late_recovery_cs_4h_rate = _block_cs_rate(recovery_after_last_shock, served_within_4h)

    return {
        "peak_avg_wait_critical": float(peak_wait),
        "peak_overtime_avg": float(peak_overtime),
        "peak_overload_auc": float(peak_overload_auc),
        "peak_queue_depth_avg": float(peak_queue),
        "peak_served_criticals": float(peak_served_criticals),
        "peak_cs_2h_rate": float(peak_cs_2h_rate),
        "peak_cs_4h_rate": float(peak_cs_4h_rate),
        "post_shift_avg_wait_critical": float(post_shift_wait),
        "post_shift_overtime_avg": float(post_shift_overtime),
        "post_shift_overload_auc": float(post_shift_overload_auc),
        "post_shift_cs_2h_rate": float(post_shift_cs_2h_rate),
        "post_shift_cs_4h_rate": float(post_shift_cs_4h_rate),
        "recovery_avg_wait_critical": float(recovery_wait),
        "recovery_overload_auc": float(recovery_overload_auc),
        "recovery_cs_2h_rate": float(recovery_cs_2h_rate),
        "recovery_cs_4h_rate": float(recovery_cs_4h_rate),
        "recovery_hours": float(recovery_hours),
        "critical_backlog_hours": float(critical_backlog_hours),
        "worst_shock_avg_wait_critical": float(worst_shock_wait),
        "worst_shock_overload_auc": float(worst_shock_overload_auc),
        "worst_shock_cs_2h_rate": float(worst_shock_cs_2h_rate),
        "worst_shock_cs_4h_rate": float(worst_shock_cs_4h_rate),
        "last_shock_avg_wait_critical": float(last_shock_wait),
        "last_shock_overload_auc": float(last_shock_overload_auc),
        "last_shock_cs_2h_rate": float(last_shock_cs_2h_rate),
        "last_shock_cs_4h_rate": float(last_shock_cs_4h_rate),
        "late_recovery_avg_wait_critical": float(late_recovery_wait),
        "late_recovery_overload_auc": float(late_recovery_overload_auc),
        "late_recovery_cs_2h_rate": float(late_recovery_cs_2h_rate),
        "late_recovery_cs_4h_rate": float(late_recovery_cs_4h_rate),
    }


@dataclass
class SimulatorConfig:
    hours: int = 24
    seed: int = 123
    arrival_rate: float = 2.0  # mean arrivals per hour


@dataclass
class StressConfig:
    """Configuration for creating high-stress scenarios.

    Attributes:
        arrival_multiplier: Multiply base arrival rate (1.0=normal, 2.0=2x stress).
        resource_fraction: Fraction of resources available (1.0=all, 0.5=half capacity).
        critical_fraction: Fraction of patients that are critical (0.2=normal, 0.5=high).
        severity_boost: Added to severity scores (0.0=normal, 0.2=higher severity).
        surge_enabled: Enable periodic patient surges.
        surge_interval: Hours between surges.
        surge_magnitude: Patients per surge event.
    """
    arrival_multiplier: float = 1.0
    resource_fraction: float = 1.0
    critical_fraction: float = 0.2
    severity_boost: float = 0.0
    surge_enabled: bool = False
    surge_interval: int = 6
    surge_magnitude: int = 5


# Preset stress configurations for easy CLI selection
STRESS_PRESETS: Dict[str, StressConfig] = {
    "baseline": StressConfig(),
    "moderate": StressConfig(
        arrival_multiplier=1.5,
        resource_fraction=0.75,
        critical_fraction=0.3,
        severity_boost=0.1,
    ),
    "high": StressConfig(
        arrival_multiplier=2.0,
        resource_fraction=0.6,
        critical_fraction=0.4,
        severity_boost=0.15,
        surge_enabled=True,
        surge_interval=6,
        surge_magnitude=5,
    ),
    "extreme": StressConfig(
        arrival_multiplier=2.5,
        resource_fraction=0.5,
        critical_fraction=0.5,
        severity_boost=0.2,
        surge_enabled=True,
        surge_interval=4,
        surge_magnitude=8,
    ),
    "ultra": StressConfig(
        arrival_multiplier=4.0,
        resource_fraction=0.3,
        critical_fraction=0.7,
        severity_boost=0.3,
        surge_enabled=True,
        surge_interval=2,
        surge_magnitude=15,
    ),
}


# ---------------------------------------------------------------------------
# Paper Table 2 — Load Regimes (target utilization matching paper)
# ---------------------------------------------------------------------------

@dataclass
class LoadRegime:
    """Paper Table 2 load regime specification.

    Attributes:
        name: Regime label.
        hours: Simulation duration.
        target_utilization: Target steady-state utilization.
        arrival_multiplier: Scale applied to base arrival rate.
    """
    name: str = "moderate"
    hours: int = 6
    target_utilization: float = 0.53
    arrival_multiplier: float = 1.0


LOAD_REGIMES: Dict[str, LoadRegime] = {
    "light":    LoadRegime(name="light",    hours=168, target_utilization=0.45, arrival_multiplier=0.7),
    "moderate": LoadRegime(name="moderate", hours=168, target_utilization=0.53, arrival_multiplier=1.0),
    "heavy":    LoadRegime(name="heavy",    hours=168, target_utilization=0.78, arrival_multiplier=1.5),
    "surge":    LoadRegime(name="surge",    hours=168, target_utilization=0.93, arrival_multiplier=2.2),
}


@dataclass(frozen=True)
class LoadSchedulePhase:
    """One non-stationary phase inside a multi-phase simulation episode."""

    regime: str
    hours: int
    arrival_multiplier: float | None = None
    resource_fraction: float | None = None
    critical_fraction: float | None = None
    severity_boost: float | None = None
    los_multiplier: float = 1.0


@dataclass(frozen=True)
class LoadSchedule:
    """Named within-episode load schedule used to stress adaptive policies."""

    name: str
    capacity_regime: str
    phases: Tuple[LoadSchedulePhase, ...]

    @property
    def total_hours(self) -> int:
        return int(sum(phase.hours for phase in self.phases))


@dataclass(frozen=True)
class ExpandedLoadSchedule:
    """Expanded per-hour schedule controls used during simulation."""

    phase_names: List[str]
    arrival_multipliers: List[float]
    resource_fractions: List[float]
    critical_fractions: List[float | None]
    severity_boosts: List[float | None]
    los_multipliers: List[float]


LOAD_SCHEDULES: Dict[str, LoadSchedule] = {
    "moderate_to_surge": LoadSchedule(
        name="moderate_to_surge",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 56),
            LoadSchedulePhase("surge", 56),
            LoadSchedulePhase("moderate", 56),
        ),
    ),
    "peak_offpeak": LoadSchedule(
        name="peak_offpeak",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase("surge", 24),
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase("heavy", 24),
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase("surge", 24),
            LoadSchedulePhase("moderate", 24),
        ),
    ),
    "multi_shift_wave": LoadSchedule(
        name="multi_shift_wave",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 36),
            LoadSchedulePhase("surge", 24),
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase("heavy", 24),
            LoadSchedulePhase("surge", 24),
            LoadSchedulePhase("moderate", 36),
        ),
    ),
    "capacity_outage": LoadSchedule(
        name="capacity_outage",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 48),
            LoadSchedulePhase("heavy", 24, resource_fraction=0.65),
            LoadSchedulePhase("surge", 24, resource_fraction=0.6),
            LoadSchedulePhase("moderate", 72),
        ),
    ),
    "discharge_slowdown": LoadSchedule(
        name="discharge_slowdown",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 48),
            LoadSchedulePhase("moderate", 48, los_multiplier=1.6),
            LoadSchedulePhase("heavy", 24, los_multiplier=1.45),
            LoadSchedulePhase("moderate", 48),
        ),
    ),
    "critical_burst": LoadSchedule(
        name="critical_burst",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 48),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.8,
                critical_fraction=0.65,
                severity_boost=0.18,
            ),
            LoadSchedulePhase("moderate", 108),
        ),
    ),
    "compound_shock": LoadSchedule(
        name="compound_shock",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase(
                "surge",
                18,
                arrival_multiplier=2.3,
                critical_fraction=0.55,
                severity_boost=0.12,
                resource_fraction=0.72,
            ),
            LoadSchedulePhase("moderate", 12),
            LoadSchedulePhase(
                "moderate",
                24,
                resource_fraction=0.55,
                los_multiplier=1.35,
            ),
            LoadSchedulePhase(
                "surge",
                18,
                arrival_multiplier=2.6,
                critical_fraction=0.65,
                severity_boost=0.20,
                resource_fraction=0.50,
                los_multiplier=1.50,
            ),
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase("heavy", 24, los_multiplier=1.30),
            LoadSchedulePhase("moderate", 24),
        ),
    ),
    "shock_ladder": LoadSchedule(
        name="shock_ladder",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 18),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.4,
                critical_fraction=0.58,
                severity_boost=0.14,
                resource_fraction=0.78,
            ),
            LoadSchedulePhase("moderate", 12),
            LoadSchedulePhase(
                "heavy",
                18,
                arrival_multiplier=1.45,
                resource_fraction=0.62,
                los_multiplier=1.25,
            ),
            LoadSchedulePhase("moderate", 12),
            LoadSchedulePhase(
                "surge",
                18,
                arrival_multiplier=2.9,
                critical_fraction=0.70,
                severity_boost=0.22,
                resource_fraction=0.48,
                los_multiplier=1.55,
            ),
            LoadSchedulePhase("moderate", 12),
            LoadSchedulePhase(
                "heavy",
                18,
                arrival_multiplier=1.65,
                critical_fraction=0.46,
                severity_boost=0.08,
                resource_fraction=0.60,
                los_multiplier=1.40,
            ),
            LoadSchedulePhase(
                "surge",
                18,
                arrival_multiplier=2.8,
                critical_fraction=0.72,
                severity_boost=0.24,
                resource_fraction=0.45,
                los_multiplier=1.65,
            ),
            LoadSchedulePhase("moderate", 30),
        ),
    ),
    "occupancy_trap": LoadSchedule(
        name="occupancy_trap",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 18),
            LoadSchedulePhase(
                "moderate",
                24,
                arrival_multiplier=1.35,
                resource_fraction=0.62,
                los_multiplier=1.45,
            ),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=3.0,
                critical_fraction=0.74,
                severity_boost=0.24,
                resource_fraction=0.55,
                los_multiplier=1.65,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                arrival_multiplier=1.25,
                resource_fraction=0.64,
                los_multiplier=1.35,
            ),
            LoadSchedulePhase(
                "surge",
                18,
                arrival_multiplier=2.8,
                critical_fraction=0.70,
                severity_boost=0.20,
                resource_fraction=0.48,
                los_multiplier=1.70,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                arrival_multiplier=1.15,
                resource_fraction=0.72,
                los_multiplier=1.30,
            ),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.6,
                critical_fraction=0.68,
                severity_boost=0.18,
                resource_fraction=0.52,
                los_multiplier=1.55,
            ),
            LoadSchedulePhase("moderate", 60),
        ),
    ),
    "second_shock_recovery": LoadSchedule(
        name="second_shock_recovery",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 18),
            LoadSchedulePhase(
                "heavy",
                30,
                arrival_multiplier=1.55,
                critical_fraction=0.40,
                severity_boost=0.08,
                resource_fraction=0.58,
                los_multiplier=1.70,
            ),
            LoadSchedulePhase(
                "moderate",
                6,
                arrival_multiplier=1.00,
                resource_fraction=0.95,
                los_multiplier=1.35,
            ),
            LoadSchedulePhase(
                "surge",
                18,
                arrival_multiplier=3.20,
                critical_fraction=0.78,
                severity_boost=0.28,
                resource_fraction=0.52,
                los_multiplier=1.85,
            ),
            LoadSchedulePhase(
                "moderate",
                6,
                arrival_multiplier=0.95,
                resource_fraction=1.00,
                los_multiplier=1.15,
            ),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.70,
                critical_fraction=0.72,
                severity_boost=0.22,
                resource_fraction=0.58,
                los_multiplier=1.60,
            ),
            LoadSchedulePhase(
                "moderate",
                78,
                arrival_multiplier=0.95,
                resource_fraction=1.00,
                los_multiplier=1.00,
            ),
        ),
    ),
    "second_shock_recovery_balanced": LoadSchedule(
        name="second_shock_recovery_balanced",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase(
                "heavy",
                24,
                arrival_multiplier=1.35,
                critical_fraction=0.45,
                severity_boost=0.10,
                resource_fraction=0.75,
                los_multiplier=1.35,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                arrival_multiplier=1.00,
                resource_fraction=1.00,
                los_multiplier=1.15,
            ),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.30,
                critical_fraction=0.65,
                severity_boost=0.18,
                resource_fraction=0.70,
                los_multiplier=1.40,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                arrival_multiplier=1.00,
                resource_fraction=1.00,
                los_multiplier=1.10,
            ),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.50,
                critical_fraction=0.72,
                severity_boost=0.22,
                resource_fraction=0.66,
                los_multiplier=1.45,
            ),
            LoadSchedulePhase(
                "moderate",
                72,
                arrival_multiplier=0.90,
                resource_fraction=1.00,
                los_multiplier=1.00,
            ),
        ),
    ),
    "second_shock_recovery_harsh": LoadSchedule(
        name="second_shock_recovery_harsh",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 16),
            LoadSchedulePhase(
                "heavy",
                26,
                arrival_multiplier=1.60,
                critical_fraction=0.38,
                severity_boost=0.06,
                resource_fraction=0.62,
                los_multiplier=1.70,
            ),
            LoadSchedulePhase(
                "moderate",
                8,
                arrival_multiplier=0.95,
                resource_fraction=0.92,
                los_multiplier=1.20,
            ),
            LoadSchedulePhase(
                "surge",
                14,
                arrival_multiplier=2.55,
                critical_fraction=0.70,
                severity_boost=0.22,
                resource_fraction=0.64,
                los_multiplier=1.55,
            ),
            LoadSchedulePhase(
                "heavy",
                10,
                arrival_multiplier=1.35,
                critical_fraction=0.52,
                severity_boost=0.12,
                resource_fraction=0.70,
                los_multiplier=1.45,
            ),
            LoadSchedulePhase(
                "moderate",
                8,
                arrival_multiplier=0.95,
                resource_fraction=0.90,
                los_multiplier=1.20,
            ),
            LoadSchedulePhase(
                "surge",
                18,
                arrival_multiplier=2.95,
                critical_fraction=0.78,
                severity_boost=0.28,
                resource_fraction=0.58,
                los_multiplier=1.70,
            ),
            LoadSchedulePhase(
                "heavy",
                14,
                arrival_multiplier=1.40,
                critical_fraction=0.50,
                severity_boost=0.10,
                resource_fraction=0.74,
                los_multiplier=1.30,
            ),
            LoadSchedulePhase(
                "moderate",
                54,
                arrival_multiplier=0.85,
                resource_fraction=1.00,
                los_multiplier=1.00,
            ),
        ),
    ),
    "second_shock_recovery_timing": LoadSchedule(
        name="second_shock_recovery_timing",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase(
                "heavy",
                20,
                arrival_multiplier=1.45,
                critical_fraction=0.42,
                severity_boost=0.08,
                resource_fraction=0.72,
                los_multiplier=1.50,
            ),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.60,
                critical_fraction=0.74,
                severity_boost=0.22,
                resource_fraction=0.68,
                los_multiplier=1.50,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                arrival_multiplier=0.85,
                resource_fraction=1.00,
                los_multiplier=1.05,
            ),
            LoadSchedulePhase(
                "surge",
                10,
                arrival_multiplier=2.80,
                critical_fraction=0.78,
                severity_boost=0.26,
                resource_fraction=0.62,
                los_multiplier=1.65,
            ),
            LoadSchedulePhase(
                "heavy",
                14,
                arrival_multiplier=1.35,
                critical_fraction=0.52,
                severity_boost=0.12,
                resource_fraction=0.76,
                los_multiplier=1.30,
            ),
            LoadSchedulePhase(
                "surge",
                6,
                arrival_multiplier=2.40,
                critical_fraction=0.70,
                severity_boost=0.20,
                resource_fraction=0.70,
                los_multiplier=1.45,
            ),
            LoadSchedulePhase(
                "moderate",
                74,
                arrival_multiplier=0.78,
                resource_fraction=1.00,
                los_multiplier=0.70,
            ),
        ),
    ),
    "second_shock_outage": LoadSchedule(
        name="second_shock_outage",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 20),
            LoadSchedulePhase(
                "heavy",
                18,
                arrival_multiplier=1.35,
                critical_fraction=0.42,
                severity_boost=0.08,
                resource_fraction=0.80,
                los_multiplier=1.25,
            ),
            LoadSchedulePhase(
                "surge",
                10,
                arrival_multiplier=2.40,
                critical_fraction=0.68,
                severity_boost=0.18,
                resource_fraction=0.62,
                los_multiplier=1.45,
            ),
            LoadSchedulePhase(
                "moderate",
                10,
                arrival_multiplier=0.90,
                resource_fraction=0.95,
                los_multiplier=1.10,
            ),
            LoadSchedulePhase(
                "heavy",
                14,
                arrival_multiplier=1.25,
                critical_fraction=0.52,
                severity_boost=0.12,
                resource_fraction=0.58,
                los_multiplier=1.55,
            ),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.70,
                critical_fraction=0.76,
                severity_boost=0.24,
                resource_fraction=0.50,
                los_multiplier=1.70,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                arrival_multiplier=0.90,
                resource_fraction=0.90,
                los_multiplier=1.05,
            ),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.30,
                critical_fraction=0.66,
                severity_boost=0.18,
                resource_fraction=0.64,
                los_multiplier=1.35,
            ),
            LoadSchedulePhase(
                "moderate",
                64,
                arrival_multiplier=0.80,
                resource_fraction=1.00,
                los_multiplier=0.72,
            ),
        ),
    ),
    "second_shock_los_drag": LoadSchedule(
        name="second_shock_los_drag",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 24),
            LoadSchedulePhase(
                "heavy",
                20,
                arrival_multiplier=1.40,
                critical_fraction=0.44,
                severity_boost=0.10,
                resource_fraction=0.75,
                los_multiplier=1.55,
            ),
            LoadSchedulePhase(
                "moderate",
                8,
                arrival_multiplier=0.90,
                resource_fraction=0.95,
                los_multiplier=1.25,
            ),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.50,
                critical_fraction=0.72,
                severity_boost=0.22,
                resource_fraction=0.66,
                los_multiplier=1.60,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                arrival_multiplier=0.85,
                resource_fraction=1.00,
                los_multiplier=1.35,
            ),
            LoadSchedulePhase(
                "heavy",
                18,
                arrival_multiplier=1.30,
                critical_fraction=0.50,
                severity_boost=0.14,
                resource_fraction=0.78,
                los_multiplier=1.70,
            ),
            LoadSchedulePhase(
                "surge",
                10,
                arrival_multiplier=2.70,
                critical_fraction=0.78,
                severity_boost=0.26,
                resource_fraction=0.60,
                los_multiplier=1.80,
            ),
            LoadSchedulePhase(
                "moderate",
                64,
                arrival_multiplier=0.78,
                resource_fraction=1.00,
                los_multiplier=0.68,
            ),
        ),
    ),
    "second_shock_peak_switch": LoadSchedule(
        name="second_shock_peak_switch",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 22),
            LoadSchedulePhase(
                "surge",
                10,
                arrival_multiplier=2.60,
                critical_fraction=0.74,
                severity_boost=0.22,
                resource_fraction=0.66,
                los_multiplier=1.45,
            ),
            LoadSchedulePhase(
                "moderate",
                10,
                arrival_multiplier=0.82,
                resource_fraction=1.00,
                los_multiplier=1.00,
            ),
            LoadSchedulePhase(
                "heavy",
                16,
                arrival_multiplier=1.35,
                critical_fraction=0.48,
                severity_boost=0.10,
                resource_fraction=0.76,
                los_multiplier=1.30,
            ),
            LoadSchedulePhase(
                "surge",
                12,
                arrival_multiplier=2.90,
                critical_fraction=0.80,
                severity_boost=0.28,
                resource_fraction=0.58,
                los_multiplier=1.65,
            ),
            LoadSchedulePhase(
                "moderate",
                8,
                arrival_multiplier=0.90,
                resource_fraction=0.92,
                los_multiplier=1.10,
            ),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.30,
                critical_fraction=0.68,
                severity_boost=0.20,
                resource_fraction=0.70,
                los_multiplier=1.30,
            ),
            LoadSchedulePhase(
                "moderate",
                82,
                arrival_multiplier=0.78,
                resource_fraction=1.00,
                los_multiplier=0.70,
            ),
        ),
    ),
    # ====================================================================
    # Additional non-stationary profiles for robustness analysis
    # ====================================================================
    # Profile: early_spike — single intense shock at hour 2, short duration
    "early_spike_timing": LoadSchedule(
        name="early_spike_timing",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 2),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=3.00,
                critical_fraction=0.82,
                severity_boost=0.30,
                resource_fraction=0.55,
                los_multiplier=1.80,
            ),
            LoadSchedulePhase("moderate", 158),
        ),
    ),
    "early_spike_harsh": LoadSchedule(
        name="early_spike_harsh",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 2),
            LoadSchedulePhase(
                "surge",
                10,
                arrival_multiplier=3.20,
                critical_fraction=0.85,
                severity_boost=0.32,
                resource_fraction=0.50,
                los_multiplier=1.90,
            ),
            LoadSchedulePhase("moderate", 156),
        ),
    ),
    "early_spike_outage": LoadSchedule(
        name="early_spike_outage",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 2),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.80,
                critical_fraction=0.78,
                severity_boost=0.26,
                resource_fraction=0.52,
                los_multiplier=1.75,
            ),
            LoadSchedulePhase(
                "heavy",
                12,
                arrival_multiplier=1.20,
                resource_fraction=0.70,
                los_multiplier=1.40,
            ),
            LoadSchedulePhase("moderate", 146),
        ),
    ),
    # Profile: prolonged_surge — low-intensity but long duration stress
    "prolonged_surge_timing": LoadSchedule(
        name="prolonged_surge_timing",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 12),
            LoadSchedulePhase(
                "heavy",
                48,
                arrival_multiplier=1.50,
                critical_fraction=0.48,
                severity_boost=0.10,
                resource_fraction=0.75,
                los_multiplier=1.45,
            ),
            LoadSchedulePhase("moderate", 108),
        ),
    ),
    "prolonged_surge_harsh": LoadSchedule(
        name="prolonged_surge_harsh",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 12),
            LoadSchedulePhase(
                "heavy",
                56,
                arrival_multiplier=1.60,
                critical_fraction=0.52,
                severity_boost=0.14,
                resource_fraction=0.72,
                los_multiplier=1.55,
            ),
            LoadSchedulePhase("moderate", 100),
        ),
    ),
    "prolonged_surge_los_drag": LoadSchedule(
        name="prolonged_surge_los_drag",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 12),
            LoadSchedulePhase(
                "heavy",
                48,
                arrival_multiplier=1.45,
                critical_fraction=0.45,
                severity_boost=0.08,
                resource_fraction=0.78,
                los_multiplier=1.70,
            ),
            LoadSchedulePhase(
                "moderate",
                20,
                los_multiplier=1.35,
            ),
            LoadSchedulePhase("moderate", 88),
        ),
    ),
    # Profile: triple_wave — 3 rapid surges with short recovery gaps
    "triple_wave_timing": LoadSchedule(
        name="triple_wave_timing",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 10),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.50,
                critical_fraction=0.68,
                severity_boost=0.18,
                resource_fraction=0.65,
                los_multiplier=1.50,
            ),
            LoadSchedulePhase("moderate", 14),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.70,
                critical_fraction=0.72,
                severity_boost=0.22,
                resource_fraction=0.62,
                los_multiplier=1.55,
            ),
            LoadSchedulePhase("moderate", 14),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.40,
                critical_fraction=0.65,
                severity_boost=0.16,
                resource_fraction=0.68,
                los_multiplier=1.45,
            ),
            LoadSchedulePhase("moderate", 106),
        ),
    ),
    "triple_wave_harsh": LoadSchedule(
        name="triple_wave_harsh",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 8),
            LoadSchedulePhase(
                "surge",
                10,
                arrival_multiplier=2.80,
                critical_fraction=0.75,
                severity_boost=0.24,
                resource_fraction=0.60,
                los_multiplier=1.60,
            ),
            LoadSchedulePhase("moderate", 10),
            LoadSchedulePhase(
                "surge",
                10,
                arrival_multiplier=3.00,
                critical_fraction=0.80,
                severity_boost=0.28,
                resource_fraction=0.55,
                los_multiplier=1.70,
            ),
            LoadSchedulePhase("moderate", 10),
            LoadSchedulePhase(
                "surge",
                10,
                arrival_multiplier=2.60,
                critical_fraction=0.70,
                severity_boost=0.20,
                resource_fraction=0.65,
                los_multiplier=1.50,
            ),
            LoadSchedulePhase("moderate", 110),
        ),
    ),
    "triple_wave_los_drag": LoadSchedule(
        name="triple_wave_los_drag",
        capacity_regime="moderate",
        phases=(
            LoadSchedulePhase("moderate", 10),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.50,
                critical_fraction=0.68,
                severity_boost=0.18,
                resource_fraction=0.65,
                los_multiplier=1.55,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                los_multiplier=1.30,
            ),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.60,
                critical_fraction=0.72,
                severity_boost=0.22,
                resource_fraction=0.62,
                los_multiplier=1.60,
            ),
            LoadSchedulePhase(
                "moderate",
                12,
                los_multiplier=1.25,
            ),
            LoadSchedulePhase(
                "surge",
                8,
                arrival_multiplier=2.40,
                critical_fraction=0.65,
                severity_boost=0.16,
                resource_fraction=0.68,
                los_multiplier=1.50,
            ),
            LoadSchedulePhase("moderate", 110),
        ),
    ),
}


LOAD_SCHEDULE_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "second_shock_family": (
        "second_shock_recovery_timing",
        "second_shock_recovery_harsh",
        "second_shock_outage",
        "second_shock_los_drag",
        "second_shock_peak_switch",
    ),
    "adaptive_stress_family": (
        "compound_shock",
        "shock_ladder",
        "occupancy_trap",
        "second_shock_recovery_timing",
        "second_shock_outage",
    ),
    "early_spike_family": (
        "early_spike_timing",
        "early_spike_harsh",
        "early_spike_outage",
    ),
    "prolonged_surge_family": (
        "prolonged_surge_timing",
        "prolonged_surge_harsh",
        "prolonged_surge_los_drag",
    ),
    "triple_wave_family": (
        "triple_wave_timing",
        "triple_wave_harsh",
        "triple_wave_los_drag",
    ),
}


def resolve_load_schedule(schedule_name: str | None) -> LoadSchedule | None:
    """Return a predefined within-episode load schedule if requested."""

    if not schedule_name:
        return None
    return LOAD_SCHEDULES.get(str(schedule_name).strip().lower())


def resolve_load_schedule_family(schedule_family_name: str | None) -> Tuple[str, ...] | None:
    """Return tuple of schedule names for an aggregate non-stationary family."""

    if not schedule_family_name:
        return None
    return LOAD_SCHEDULE_FAMILIES.get(str(schedule_family_name).strip().lower())


def expand_load_schedule(
    schedule: LoadSchedule | None,
    *,
    hours: int,
) -> ExpandedLoadSchedule:
    """Expand a named schedule into per-hour regime and stress-control arrays."""

    if schedule is None:
        return ExpandedLoadSchedule(
            phase_names=["stationary"] * hours,
            arrival_multipliers=[1.0] * hours,
            resource_fractions=[1.0] * hours,
            critical_fractions=[None] * hours,
            severity_boosts=[None] * hours,
            los_multipliers=[1.0] * hours,
        )

    phase_names: List[str] = []
    multipliers: List[float] = []
    resource_fractions: List[float] = []
    critical_fractions: List[float | None] = []
    severity_boosts: List[float | None] = []
    los_multipliers: List[float] = []
    for phase in schedule.phases:
        regime = LOAD_REGIMES.get(phase.regime, LOAD_REGIMES["moderate"])
        for _ in range(phase.hours):
            phase_names.append(str(phase.regime))
            multipliers.append(
                float(
                    phase.arrival_multiplier
                    if phase.arrival_multiplier is not None
                    else regime.arrival_multiplier
                )
            )
            resource_fractions.append(
                float(phase.resource_fraction if phase.resource_fraction is not None else 1.0)
            )
            critical_fractions.append(
                float(phase.critical_fraction) if phase.critical_fraction is not None else None
            )
            severity_boosts.append(
                float(phase.severity_boost) if phase.severity_boost is not None else None
            )
            los_multipliers.append(float(max(0.25, phase.los_multiplier)))

    if not phase_names:
        return ExpandedLoadSchedule(
            phase_names=["stationary"] * hours,
            arrival_multipliers=[1.0] * hours,
            resource_fractions=[1.0] * hours,
            critical_fractions=[None] * hours,
            severity_boosts=[None] * hours,
            los_multipliers=[1.0] * hours,
        )

    if len(phase_names) < hours:
        pad_name = phase_names[-1]
        pad_mult = multipliers[-1]
        pad_res = resource_fractions[-1]
        pad_crit = critical_fractions[-1]
        pad_sev = severity_boosts[-1]
        pad_los = los_multipliers[-1]
        phase_names.extend([pad_name] * (hours - len(phase_names)))
        multipliers.extend([pad_mult] * (hours - len(multipliers)))
        resource_fractions.extend([pad_res] * (hours - len(resource_fractions)))
        critical_fractions.extend([pad_crit] * (hours - len(critical_fractions)))
        severity_boosts.extend([pad_sev] * (hours - len(severity_boosts)))
        los_multipliers.extend([pad_los] * (hours - len(los_multipliers)))

    return ExpandedLoadSchedule(
        phase_names=phase_names[:hours],
        arrival_multipliers=multipliers[:hours],
        resource_fractions=resource_fractions[:hours],
        critical_fractions=critical_fractions[:hours],
        severity_boosts=severity_boosts[:hours],
        los_multipliers=los_multipliers[:hours],
    )


def _active_resource_ids_by_fraction(
    resources: List[Resource],
    *,
    seed: int,
    fraction: float,
) -> set[str]:
    """Choose a deterministic per-unit active-resource subset for outage schedules."""

    fraction = float(np.clip(fraction, 0.0, 1.0))
    if fraction >= 0.999:
        return {r.rid for r in resources}

    rng = _rng(seed + 7919)
    by_unit: Dict[str, List[Resource]] = defaultdict(list)
    for resource in resources:
        by_unit[resource.unit].append(resource)

    active: set[str] = set()
    for unit, unit_resources in by_unit.items():
        ordered = list(unit_resources)
        rng.shuffle(ordered)
        keep = max(1, int(math.ceil(len(ordered) * fraction)))
        active.update(r.rid for r in ordered[:keep])
    return active


def synthetic_patients_stressed(
    n: int, seed: int = 42, start_id: int = 0, stress: Optional[StressConfig] = None
) -> List[Patient]:
    """Generate synthetic patients with stress parameters.

    Args:
        n: Number of patients to generate.
        seed: Random seed for generation.
        start_id: Starting ID offset for patient IDs.
        stress: Stress configuration to modify patient characteristics.

    Returns:
        List of synthetic Patient instances.
    """
    stress = stress or StressConfig()
    rng = _rng(seed)
    out: List[Patient] = []
    for i in range(n):
        sev = float(np.clip(rng.uniform(0.1, 0.95) + stress.severity_boost, 0.1, 1.0))
        u = rng.uniform()
        # Adjust critical fraction
        if u < stress.critical_fraction:
            tier = AcuityTier.critical
        elif u < 0.7:
            tier = AcuityTier.serious
        else:
            tier = AcuityTier.stable
        dx = str(rng.choice(["pneumonia", "sepsis", "neuro_trauma", "post_op"]))
        grp = str(rng.choice(["A", "B", "C"])) if rng.uniform() < 0.7 else None
        # Add optional isolation feature
        iso_feat = {"isolation": 1.0} if rng.uniform() < 0.15 else {}
        iso_feat.update(_synthesize_clinical_features(rng, sev, tier, dx))
        out.append(
            Patient(
                pid=f"P{start_id + i}",
                acuity_tier=tier,
                severity_score=sev,
                diagnosis=dx,
                features=iso_feat,
                group=grp,
            )
        )
    return out


def synthetic_resources_stressed(seed: int = 99, stress: Optional[StressConfig] = None) -> List[Resource]:
    """Generate synthetic resources with capacity constraints.

    Args:
        seed: Random seed for generation.
        stress: Stress configuration to reduce resource availability.

    Returns:
        List of synthetic Resource instances.
    """
    stress = stress or StressConfig()
    rng = _rng(seed)
    units = ["MICU", "SICU", "NeuroICU"]
    out: List[Resource] = []
    rid = 0
    # Adjust resource count based on stress
    resources_per_unit = max(1, int(4 * stress.resource_fraction))
    for u in units:
        for _ in range(resources_per_unit):
            v = rng.uniform()
            if v < 0.5:
                rtype = ResourceType.icu_bed
            elif v < 0.8:
                rtype = ResourceType.vent
            else:
                rtype = ResourceType.crrt
            res_rank = float(rng.uniform(0.8, 1.5) if rtype != ResourceType.icu_bed else rng.uniform(0.6, 1.2))
            out.append(
                Resource(rid=f"R{rid}", rtype=rtype, unit=u, capability={"isolation": bool(rng.integers(0,2))}, resilience_rank=res_rank)
            )
            rid += 1
    return out


def _synthetic_resources_scaled(
    seed: int = 99,
    arrival_rate: float = 2.0,
    target_utilization: float = 0.53,
    arrival_multiplier: float = 1.0,
    n_units: int = 3,
) -> List[Resource]:
    """Create synthetic resources scaled to achieve target utilization.

    Uses DummyLOSModel's weighted-average LOS to compute the number of beds
    needed via Little's Law: beds = lambda * E[LOS] / target_occupancy.

    Args:
        seed: Random seed for generation.
        arrival_rate: Base arrival rate (patients/hour).
        target_utilization: Target steady-state occupancy (0-1).
        arrival_multiplier: Scale factor on arrival rate.
        n_units: Number of ICU units.

    Returns:
        List of Resource instances sized for target utilization.
    """
    rng = _rng(seed)
    effective_arrival = arrival_rate * arrival_multiplier

    # Effective mean LOS in simulation dynamics, accounting for
    # fast-turnover icu_bed resources being reused disproportionately.
    # Tuned to produce realistic queueing pressure at target utilization.
    mean_los = 14.0

    needed_beds = effective_arrival * mean_los / max(0.1, target_utilization)
    total_beds = max(6, min(int(math.ceil(needed_beds)), 300))
    beds_per_unit = max(2, total_beds // n_units)

    units = ["MICU", "SICU", "NeuroICU"][:n_units]
    out: List[Resource] = []
    rid = 0
    for u in units:
        for _ in range(beds_per_unit):
            v = rng.uniform()
            if v < 0.5:
                rtype = ResourceType.icu_bed
            elif v < 0.8:
                rtype = ResourceType.vent
            else:
                rtype = ResourceType.crrt
            res_rank = float(
                rng.uniform(0.8, 1.5)
                if rtype != ResourceType.icu_bed
                else rng.uniform(0.6, 1.2)
            )
            out.append(
                Resource(
                    rid=f"R{rid}",
                    rtype=rtype,
                    unit=u,
                    capability={"isolation": bool(rng.integers(0, 2))},
                    resilience_rank=res_rank,
                )
            )
            rid += 1
    return out


def _calibrated_patients(
    n: int,
    rng: np.random.Generator,
    profile: Any,
    start_id: int = 0,
) -> List[Patient]:
    """Generate patients using calibrated MIMIC-III distributions.

    Args:
        n: Number of patients to generate.
        rng: NumPy random generator.
        profile: CalibratedProfile instance.
        start_id: Starting patient ID offset.

    Returns:
        List of Patient instances with calibrated parameters.
    """
    try:
        from scipy.stats import beta as beta_dist  # type: ignore
        sev_samples = beta_dist.rvs(
            profile.severity_beta_a, profile.severity_beta_b, size=n, random_state=rng
        )
    except Exception:
        sev_samples = rng.beta(profile.severity_beta_a, profile.severity_beta_b, size=n)

    # Build acuity CDF
    crit_f = profile.acuity_fractions.get("critical", 0.16)
    serious_f = profile.acuity_fractions.get("serious", 0.11)
    # stable is remainder

    # Diagnosis: sample directly from phenotype-keyed proportions
    diag_labels = list(profile.diagnosis_proportions.keys())
    diag_probs = np.array([profile.diagnosis_proportions[k] for k in diag_labels], dtype=float)
    diag_probs = diag_probs / diag_probs.sum()

    # Backward compat: if old profile has admission_type keys, remap them
    _legacy_map = {
        "EMERGENCY": "sepsis",
        "ELECTIVE": "post_op",
        "URGENT": "general_medical",
        "NEWBORN": "general_medical",
    }
    _is_legacy = any(k.isupper() for k in diag_labels)

    # Demographics from profile
    age_mean = getattr(profile, "age_mean", 63.0)
    age_std = getattr(profile, "age_std", 17.0)
    male_frac = getattr(profile, "male_fraction", 0.56)

    out: List[Patient] = []
    for i in range(n):
        sev = float(np.clip(sev_samples[i], 0.1, 0.95))
        u = float(rng.uniform())
        if u < crit_f:
            tier = AcuityTier.critical
        elif u < crit_f + serious_f:
            tier = AcuityTier.serious
        else:
            tier = AcuityTier.stable

        raw_dx = str(rng.choice(diag_labels, p=diag_probs))
        if _is_legacy:
            dx = _legacy_map.get(raw_dx, "general_medical")
        else:
            dx = raw_dx

        grp = str(rng.choice(["A", "B", "C"])) if rng.uniform() < 0.7 else None
        iso_feat: Dict[str, float] = {"isolation": 1.0} if rng.uniform() < 0.15 else {}

        # Add age and gender features for LR mortality model
        age = float(np.clip(rng.normal(age_mean, age_std), 18.0, 100.0))
        gender_numeric = 1.0 if rng.uniform() < male_frac else 0.0
        iso_feat.update(
            _synthesize_clinical_features(
                rng,
                sev,
                tier,
                dx,
                age=age,
                gender_numeric=gender_numeric,
            )
        )

        out.append(
            Patient(
                pid=f"P{start_id + i}",
                acuity_tier=tier,
                severity_score=sev,
                diagnosis=dx,
                features=iso_feat,
                group=grp,
            )
        )
    return out


def _calibrated_resources(
    profile: Any,
    seed: int = 99,
    target_occupancy: float = 0.75,
    n_units: int = 3,
    planning_horizon_hours: int = 168,
) -> List[Resource]:
    """Create resources scaled to calibrated LOS so the ICU has turnover.

    Computes needed capacity from ``arrival_rate × mean_LOS / target_occupancy``
    and distributes beds evenly across *n_units* ICU wards.

    Args:
        profile: CalibratedProfile with arrival_rates_by_hour and
                 los_lognormal_params.
        seed: Random seed for resource attribute generation.
        target_occupancy: Desired steady-state occupancy (0-1).
        n_units: Number of ICU units.
        planning_horizon_hours: Finite-horizon cap used for operational LOS.

    Returns:
        List of Resource instances sized to avoid deadlock.
    """
    rng = _rng(seed)

    # Mean arrival rate across 24 hours
    mean_arrival = float(np.mean(profile.arrival_rates_by_hour))

    # Weighted-average mean LOS (hours) across severity buckets
    # Use 5-bucket params if available, fallback to 3-bucket
    los_params_src = getattr(profile, "los_lognormal_params_5", {})
    if los_params_src:
        bucket_weights = {"very_low": 0.20, "low": 0.30, "medium": 0.25, "high": 0.15, "very_high": 0.10}
    else:
        los_params_src = profile.los_lognormal_params
        bucket_weights = {"low": 0.50, "medium": 0.35, "high": 0.15}
    mean_los = 0.0
    los_rng = np.random.default_rng(seed + 17)
    for bucket, weight in bucket_weights.items():
        params = los_params_src.get(bucket, [3.0, 0.8])
        mu, sigma = params[0], params[1]
        raw_samples = los_rng.lognormal(mean=mu, sigma=sigma, size=4096)
        bucket_mean = float(np.mean(np.minimum(raw_samples, planning_horizon_hours)))
        mean_los += weight * bucket_mean

    # Steady-state: needed_beds = arrival_rate * mean_LOS
    # Scale by target occupancy to allow headroom
    needed_beds = mean_arrival * mean_los / max(0.1, target_occupancy)
    # Ensure at least 6 beds, cap at a reasonable maximum
    total_beds = max(6, min(int(math.ceil(needed_beds)), 300))
    beds_per_unit = max(2, total_beds // n_units)

    units = ["MICU", "SICU", "NeuroICU"][:n_units]
    out: List[Resource] = []
    rid = 0
    for u in units:
        for _ in range(beds_per_unit):
            v = rng.uniform()
            if v < 0.5:
                rtype = ResourceType.icu_bed
            elif v < 0.8:
                rtype = ResourceType.vent
            else:
                rtype = ResourceType.crrt
            res_rank = float(
                rng.uniform(0.8, 1.5)
                if rtype != ResourceType.icu_bed
                else rng.uniform(0.6, 1.2)
            )
            out.append(
                Resource(
                    rid=f"R{rid}",
                    rtype=rtype,
                    unit=u,
                    capability={"isolation": bool(rng.integers(0, 2))},
                    resilience_rank=res_rank,
                )
            )
            rid += 1
    return out


def _trace_resources(
    trace_cohort: Any,
    base_arrival_rate: float = 2.0,
    seed: int = 99,
    target_occupancy: float = 0.75,
    planning_horizon_hours: int = 168,
    bed_scale: float = 1.0,
) -> List[Resource]:
    """Size ICU beds to the *real* cohort load via Little's Law.

    needed_beds = arrival_rate x mean_real_LOS / target_occupancy, distributed
    across the real first-care-units observed in the cohort.

    ``bed_scale`` < 1 deliberately undersizes the ICU relative to the real
    patient stream (a smaller unit facing the same demand) to reach a contended
    operating point comparable to the original benchmark.
    """
    rng = _rng(seed)
    from .trace_loader import residual_los_config
    _r_on, _r_td, _r_op, _r_fl = residual_los_config()
    _ml = (trace_cohort.mean_residual_los_hours(_r_td, _r_op, _r_fl)
           if _r_on else trace_cohort.mean_los_hours())
    mean_los = min(float(_ml), float(planning_horizon_hours))
    needed = base_arrival_rate * mean_los / max(0.1, target_occupancy)
    total_beds = max(6, min(int(math.ceil(needed * float(bed_scale))), 400))

    # Real units present in the cohort (fall back to a standard 3-unit ICU).
    units = sorted({p.group for p in trace_cohort.patients if p.group}) or ["MICU", "SICU", "NeuroICU"]
    beds_per_unit = max(2, total_beds // len(units))

    out: List[Resource] = []
    rid = 0
    for u in units:
        for _ in range(beds_per_unit):
            v = rng.uniform()
            if v < 0.5:
                rtype = ResourceType.icu_bed
            elif v < 0.8:
                rtype = ResourceType.vent
            else:
                rtype = ResourceType.crrt
            res_rank = float(
                rng.uniform(0.8, 1.5) if rtype != ResourceType.icu_bed else rng.uniform(0.6, 1.2)
            )
            out.append(
                Resource(
                    rid=f"R{rid}",
                    rtype=rtype,
                    unit=u,
                    capability={"isolation": bool(rng.integers(0, 2))},
                    resilience_rank=res_rank,
                )
            )
            rid += 1
    return out


def run_simulation(
    hours: int = 24,
    seed: int = 123,
    batch_size: int = 12,
    policy: str | None = None,
    thresholds: Optional[PCRThresholds] = None,
    shadow_cfg: Optional[ShadowPriceConfig] = None,
    ops_cfg: Optional[OpsConfig] = None,
    bandit_cfg: Optional[BanditConfig] = None,
    logger: Optional[JSONLogger] = None,
    stress: Optional[StressConfig] = None,
    mortality_model: Optional[MortalityModel] = None,
    los_model: Optional[LOSModel] = None,
    calibration: Optional[CalibrationConfig] = None,
    collect_timeseries: bool = False,
    target_utilization: Optional[float] = None,
    load_schedule: LoadSchedule | None = None,
    trace_cohort: Any = None,
    trace_bed_scale: float = 1.0,
    trace_delay_slope_scale: float = 1.0,
    trace_use_pred_los: bool = False,
    trace_resample: bool = False,
    trace_no_los: bool = False,
) -> Dict[str, Any]:
    """Run an ICU simulation and return KPI metrics.

    The simulation generates arrivals by Poisson process, scores candidate pairs,
    prunes, assigns micro-batches, and updates bandit and shadow prices.

    Supports optional calibrated parameters from MIMIC-III and custom models.

    Args:
        hours: Total simulation duration in hours.
        seed: Random seed for reproducibility.
        batch_size: Number of queue head patients to consider per tick.
        policy: Baseline policy name (None for bandit).
        thresholds: PCR thresholds configuration.
        shadow_cfg: Shadow price configuration.
        ops_cfg: Operations configuration.
        bandit_cfg: Bandit configuration.
        logger: JSON logger for decision/metric logging.
        stress: Stress configuration for high-load scenarios.
        mortality_model: Optional custom mortality model (overrides default).
        los_model: Optional custom LOS model (overrides default).
        calibration: Optional calibration config to load a CalibratedProfile.
        collect_timeseries: If True, collect per-tick data in result['_timeseries'].
        target_utilization: If set, scale resources to achieve this occupancy level.
        load_schedule: Optional within-episode schedule of regime shifts.

    Returns:
        Dictionary of aggregate KPI metrics (and optional '_timeseries' key).
    """

    rng = _rng(seed)
    thresholds = thresholds or PCRThresholds()
    shadow_cfg = shadow_cfg or ShadowPriceConfig()
    ops_cfg = ops_cfg or OpsConfig()
    bandit_cfg = bandit_cfg or BanditConfig()
    logger = logger or JSONLogger()
    stress = stress or StressConfig()
    schedule = load_schedule
    expanded_schedule = expand_load_schedule(schedule, hours=hours)
    phase_names = expanded_schedule.phase_names
    phase_arrival_multipliers = expanded_schedule.arrival_multipliers
    phase_resource_fractions = expanded_schedule.resource_fractions
    phase_critical_fractions = expanded_schedule.critical_fractions
    phase_severity_boosts = expanded_schedule.severity_boosts
    phase_los_multipliers = expanded_schedule.los_multipliers
    if schedule is not None and target_utilization is None:
        capacity_regime = LOAD_REGIMES.get(schedule.capacity_regime, LOAD_REGIMES["moderate"])
        target_utilization = capacity_regime.target_utilization

    # Load calibration profile if configured
    cal_profile = None
    if calibration and calibration.enabled and calibration.profile_json_path:
        from .calibration import load_profile
        cal_profile = load_profile(calibration.profile_json_path)

    # Initialize models: injected → calibrated → default
    if mortality_model is not None:
        mort: MortalityModel = mortality_model
    elif cal_profile is not None:
        mort = CalibratedMortalityModel(
            mortality_by_acuity=cal_profile.mortality_by_acuity,
            mortality_by_severity_bucket=cal_profile.mortality_by_severity_bucket,
            overall_mortality_rate=cal_profile.overall_mortality_rate,
            seed=seed,
            lr_coefficients=getattr(cal_profile, "mortality_lr_coefficients", None),
            lr_feature_names=getattr(cal_profile, "mortality_lr_feature_names", None),
            lr_scaler_mean=getattr(cal_profile, "mortality_lr_scaler_mean", None),
            lr_scaler_scale=getattr(cal_profile, "mortality_lr_scaler_scale", None),
        )
    else:
        mort = DummyMortalityModel(seed=seed)

    if los_model is not None:
        los: LOSModel = los_model
    elif cal_profile is not None:
        # Prefer 5-bucket params if available
        los_params = getattr(cal_profile, "los_lognormal_params_5", {})
        if not los_params:
            los_params = cal_profile.los_lognormal_params
        los_mu = {k: v[0] for k, v in los_params.items()}
        los_sigma = {k: v[1] for k, v in los_params.items()}
        los = CalibratedLOSModel(
            los_lognormal_mu=los_mu,
            los_lognormal_sigma=los_sigma,
            seed=seed + 1,
        )
    else:
        los = DummyLOSModel(seed=seed + 1)

    # Trace-driven override: real recorded LOS and real outcome drive the
    # patient stream. Explicitly injected models still win over the trace
    # defaults so callers can mix-and-match.
    trace_pool: List[Patient] = []
    trace_hour_weights: Optional[np.ndarray] = None
    scoring_los = None  # defaults to the occupancy model (set below)
    # Residual-LOS occupancy config. Read unconditionally so the
    # occupancy loop below has these in scope for trace and non-trace runs alike;
    # the per-patient guard (TRACE_LOS_KEY in features) confines it to real stays.
    from .trace_loader import residual_los_config, to_residual, TRACE_LOS_KEY
    _res_on, _res_tdec, _res_opt, _res_floor = residual_los_config()
    if trace_cohort is not None:
        from .trace_loader import TraceLOSModel, TracePredLOSModel
        if los_model is None:
            los = TraceLOSModel()
        # Controller SCORING uses the Transformer-MoE predicted LOS (deployable),
        # while OCCUPANCY (below) replays the real recorded LOS via `los`.
        if trace_use_pred_los:
            scoring_los = TracePredLOSModel()
        # no_los ablation: strip the LOS signal from the CONTROLLER's scoring
        # (constant LOS -> COCO/score see no duration info) while OCCUPANCY still
        # replays the real recorded LOS via `los`. Isolates the contribution of the
        # Transformer-MoE LOS predictor to the allocation win. Overrides pred LOS.
        if trace_no_los:
            from .models import ConstantLOSModel
            scoring_los = ConstantLOSModel(hours=24.0)
        if mortality_model is None:
            # Real recorded LOS drives stay duration; mortality risk is a
            # gradient fitted on these same real patients (real features ->
            # real death), reusing the validated delay/benefit/quantile logic.
            lr = getattr(trace_cohort, "mortality_lr", None) or {}
            mort = CalibratedMortalityModel(
                mortality_by_acuity=getattr(trace_cohort, "mortality_by_acuity", None) or {},
                mortality_by_severity_bucket=getattr(trace_cohort, "mortality_by_severity_bucket", None) or {},
                overall_mortality_rate=float(getattr(trace_cohort, "overall_mortality_rate", 0.115)),
                seed=seed,
                lr_coefficients=lr.get("coefficients") or None,
                lr_feature_names=lr.get("feature_names") or None,
                lr_scaler_mean=lr.get("scaler_mean") or None,
                lr_scaler_scale=lr.get("scaler_scale") or None,
                delay_slope_scale=trace_delay_slope_scale,
            )
        trace_pool = list(trace_cohort.patients)
        # Per-seed cohort resampling: the trace pool is consumed sequentially from
        # the front (~1.5k stays/sim over 336h), so without shuffling every seed
        # replays the SAME front of the sorted cohort and the back of a large pool
        # is never exercised. Shuffling with an INDEPENDENT generator (keyed on the
        # sim seed, leaving the main `rng` arrival stream untouched) makes each seed
        # draw a different random subset of the full cohort -> the experiment covers
        # all stays across seeds and CIs reflect patient-sampling variance. The
        # shuffle is identical across policies at a given seed, so paired
        # policy-vs-policy comparisons are preserved. Arrival *timing* is unaffected
        # (it comes from trace_hour_weights, not pool order).
        if trace_resample:
            np.random.default_rng(seed).shuffle(trace_pool)
        trace_hour_weights = np.asarray(trace_cohort.arrival_hour_weights, dtype=float)
        # R2 stress-test: override the empirical hour-of-day arrival shape with a
        # uniform 24-hour process when requested. Only
        # this weighting changes; everything else (schedules, policies, resources)
        # is identical, so paired comparisons remain valid.
        if os.environ.get("PCR_ARRIVAL_MODEL") == "uniform":
            trace_hour_weights = np.full(24, 1.0 / 24.0, dtype=float)

    # Scoring LOS defaults to the occupancy model unless a distinct scoring model
    # was set (trace + Transformer-MoE). Occupancy always reads `los` directly.
    models = ScoreModels(mort=mort, los=scoring_los if scoring_los is not None else los)
    occupancy_los = los
    bandit = PCRCocoBandit(bandit_cfg, seed=seed)
    trace_ptr = 0  # next real patient to admit from the trace pool

    # Resource generation: trace > calibrated > synthetic
    if trace_cohort is not None:
        t_occ = target_utilization if target_utilization else 0.75
        resources = _trace_resources(
            trace_cohort,
            base_arrival_rate=2.0,
            seed=seed,
            target_occupancy=t_occ,
            planning_horizon_hours=hours,
            bed_scale=trace_bed_scale,
        )
    elif cal_profile is not None:
        t_occ = target_utilization if target_utilization else 0.75
        resources = _calibrated_resources(
            cal_profile,
            seed=seed,
            target_occupancy=t_occ,
            planning_horizon_hours=hours,
        )
    elif target_utilization is not None:
        # Scale synthetic resources to achieve target utilization (Little's Law)
        resources = _synthetic_resources_scaled(
            seed=seed,
            arrival_rate=2.0,  # matches base_lam mean in simulation loop
            target_utilization=target_utilization,
            arrival_multiplier=stress.arrival_multiplier,
        )
    else:
        resources = synthetic_resources_stressed(seed=seed, stress=stress)
    pi_by_unit = {u: shadow_cfg.initial_pi_by_unit.get(u, 1.0) for u in {r.unit for r in resources}}

    # Queues and accounting
    queue: Deque[Patient] = deque()
    patient_arrival_time: Dict[str, int] = {}  # Track first arrival time per patient
    patient_id_counter = 0

    # Metrics accumulators
    served_criticals = 0
    critical_arrivals_total = 0
    critical_served_within_2h = 0
    critical_served_within_4h = 0
    unserved_criticals_total = 0
    deaths_averted_proxy = 0.0
    deaths_averted_prev = 0.0  # Track for per-tick delta
    overtime_proxy = 0.0
    overtime_prev = 0.0
    wait_times_critical: List[float] = []  # Wait times of assigned criticals
    wait_times_by_group: Dict[str, List[float]] = defaultdict(list)  # All assigned waits by group
    all_served_pids: set[str] = set()  # Track all patients who were served
    prev_weight_idx = -1
    prev_queue_depth = 0.0
    hours_since_shock_end: Optional[int] = None

    # Track per-resource occupancy
    active_assignments: List[ActiveAssignment] = []  # List of active assignments
    busy_resources: set[str] = set()  # Set of resource IDs currently occupied

    # Timeseries collection
    timeseries: Dict[str, List[Any]] = {
        "hour": [],
        "occupancy_by_unit": [],
        "queue_depth": [],
        "arrivals": [],
        "deaths_averted_cumulative": [],
        "shadow_prices": [],
        "bandit_weights": [],
        "bandit_weight_idx": [],
        "bandit_reward": [],
        "mix_adaptive": [],
        "mix_fixed": [],
        "mix_pcr_first": [],
        "critical_pressure": [],
        "pcr_backlog": [],
        "assigned_pcr_patients": [],
        "assignments_this_tick": [],
        "served_critical_wait": [],
        "served_critical_count": [],
        "critical_arrivals_count": [],
        "critical_served_within_2h_count": [],
        "critical_served_within_4h_count": [],
        "overtime_tick": [],
        "schedule_phase": [],
        "arrival_multiplier": [],
        "resource_fraction": [],
        "los_multiplier": [],
        "post_shift_signal": [],
        "late_recovery_signal": [],
    } if collect_timeseries else {}

    for hour in range(hours):
        time = hour
        tick_assignments_count = 0

        # Tick active assignments: decrement remaining LOS, free resources when done
        new_active = []
        for assignment in active_assignments:
            assignment.remaining_los -= 1.0
            if assignment.remaining_los <= 0.0:
                # Free resource
                busy_resources.discard(assignment.rid)
            else:
                new_active.append(assignment)
        active_assignments = new_active

        # Compute current occupancy by unit from active assignments and schedule-specific capacity.
        phase_resource_fraction = (
            phase_resource_fractions[hour]
            if hour < len(phase_resource_fractions)
            else 1.0
        )
        active_resource_ids = _active_resource_ids_by_fraction(
            resources,
            seed=seed,
            fraction=phase_resource_fraction,
        )
        unit_counts = {u: 0 for u in pi_by_unit.keys()}
        unit_capacity = {
            u: sum(1 for r in resources if r.unit == u and r.rid in active_resource_ids)
            for u in pi_by_unit.keys()
        }
        for assignment in active_assignments:
            unit_counts[assignment.unit] += 1
        occ_by_unit = {
            u: float(unit_counts[u]) / max(1.0, unit_capacity[u]) for u in pi_by_unit.keys()
        }

        # Arrivals: calibrated or synthetic
        if cal_profile is not None:
            base_lam = cal_profile.arrival_rates_by_hour[hour % 24]
        else:
            base_lam = 2.0 + 2.0 * np.sin(2 * np.pi * hour / 24.0)
        phase_multiplier = (
            phase_arrival_multipliers[hour]
            if hour < len(phase_arrival_multipliers)
            else stress.arrival_multiplier
        )
        phase_critical_fraction = (
            phase_critical_fractions[hour]
            if hour < len(phase_critical_fractions)
            else None
        )
        phase_severity_boost = (
            phase_severity_boosts[hour]
            if hour < len(phase_severity_boosts)
            else None
        )
        phase_los_multiplier = (
            phase_los_multipliers[hour]
            if hour < len(phase_los_multipliers)
            else 1.0
        )
        arrival_ratio = float(phase_multiplier / max(1e-6, stress.arrival_multiplier))
        capacity_shock_level = max(0.0, 1.0 - float(phase_resource_fraction))
        los_stretch_level = max(0.0, float(phase_los_multiplier) - 1.0)
        shock_active = bool(
            arrival_ratio > 1.05 or capacity_shock_level > 0.02 or los_stretch_level > 0.05
        )
        if shock_active:
            hours_since_shock_end = -1
        elif hours_since_shock_end is not None:
            hours_since_shock_end += 1

        post_shift_phase_signal = 0.0
        late_recovery_phase_signal = 0.0
        if hours_since_shock_end is not None and not shock_active:
            h_after = int(hours_since_shock_end)
            if 0 <= h_after <= 12:
                post_shift_phase_signal = 1.0
            elif 13 <= h_after <= 48:
                late_recovery_phase_signal = 1.0
        lam = base_lam * phase_multiplier
        # Trace-driven arrivals follow the real hour-of-day admission shape
        # (mean preserved; 24*weight has mean 1 across the day).
        if trace_hour_weights is not None:
            lam *= float(24.0 * trace_hour_weights[hour % 24])
        n_arr = int(rng.poisson(max(0.1, lam)))

        # Add surge if enabled
        if stress.surge_enabled and hour > 0 and hour % stress.surge_interval == 0:
            n_arr += stress.surge_magnitude

        # Patient generation: trace (real records) > calibrated > synthetic
        if trace_cohort is not None:
            if trace_ptr >= len(trace_pool):
                new_pts = []  # trace exhausted: no further arrivals
            else:
                new_pts = trace_pool[trace_ptr:trace_ptr + n_arr]
                trace_ptr += len(new_pts)
            n_arr = len(new_pts)
        elif cal_profile is not None:
            new_pts = _calibrated_patients(n_arr, rng, cal_profile, start_id=patient_id_counter)
        else:
            phase_stress = replace(
                stress,
                critical_fraction=(
                    float(phase_critical_fraction)
                    if phase_critical_fraction is not None
                    else stress.critical_fraction
                ),
                severity_boost=(
                    float(phase_severity_boost)
                    if phase_severity_boost is not None
                    else stress.severity_boost
                ),
            )
            new_pts = synthetic_patients_stressed(
                n_arr,
                seed=seed + hour,
                start_id=patient_id_counter,
                stress=phase_stress,
            )
        patient_id_counter += n_arr
        critical_arrivals_this_tick = sum(
            1 for p in new_pts if p.acuity_tier == AcuityTier.critical
        )
        critical_arrivals_total += critical_arrivals_this_tick
        for p in new_pts:
            queue.append(p)
            patient_arrival_time[p.pid] = hour

        state = ICUState(
            time=hour,
            occupancy_by_unit=occ_by_unit.copy(),
            queue_depth=float(len(queue)),
            arrival_rate=lam,
        )
        queue_growth = max(0.0, float(state.queue_depth) - float(prev_queue_depth))
        # Overtime proxy this tick: queue pressure relative to capacity (count every tick)
        total_capacity = max(1, sum(unit_capacity.values()))
        overtime_this_tick = float(len(queue)) / float(total_capacity)
        overtime_proxy += overtime_this_tick

        # Build candidate pairs from first batch_size in queue and free resources
        candidates: List[Tuple[Patient, Resource]] = []
        pts_list = list(queue)[:batch_size]
        peak_candidate_scan_mode = bool(
            policy is None
            and shock_active
            and post_shift_phase_signal <= 0.0
            and late_recovery_phase_signal <= 0.0
        )
        if peak_candidate_scan_mode:
            extra_critical: List[Patient] = []
            tail_window = list(queue)[batch_size : batch_size + max(12, 2 * batch_size)]
            for patient in tail_window:
                if patient.acuity_tier != AcuityTier.critical:
                    continue
                wait_h = float(hour - patient_arrival_time.get(patient.pid, hour))
                if 0.5 <= wait_h <= 4.5:
                    extra_critical.append(patient)
                if len(extra_critical) >= max(2, batch_size // 3):
                    break
            if extra_critical:
                merged_patients: Dict[str, Patient] = {}
                for patient in pts_list + extra_critical:
                    merged_patients[patient.pid] = patient
                pts_list = list(merged_patients.values())
        free_resources = [
            r for r in resources if r.rid not in busy_resources and r.rid in active_resource_ids
        ]

        for p in pts_list:
            for r in free_resources:
                # Compatibility filters:
                # 1. ECMO only for critical
                if r.rtype == ResourceType.ecmo and p.acuity_tier != AcuityTier.critical:
                    continue
                # 2. Vents discouraged for stable unless severity >= 0.6
                if r.rtype == ResourceType.vent and (
                    p.acuity_tier == AcuityTier.stable and p.severity_score < 0.6
                ):
                    continue
                # 3. Isolation capability must match if patient has isolation feature
                if "isolation" in p.features and p.features["isolation"] > 0.5:
                    if not r.capability.get("isolation", False):
                        continue
                candidates.append((p, r))

        critical_pressure, pcr_backlog = _critical_queue_pressure(
            queue, patient_arrival_time, hour, head_size=max(batch_size, 8)
        )
        peak_sla_window_critical = 0
        if shock_active and post_shift_phase_signal <= 0.0 and late_recovery_phase_signal <= 0.0:
            for patient in list(queue)[: max(batch_size, 14)]:
                if patient.acuity_tier != AcuityTier.critical:
                    continue
                wait_h = float(hour - patient_arrival_time.get(patient.pid, hour))
                if 1.0 <= wait_h <= 4.5:
                    peak_sla_window_critical += 1
        peak_sla_mode = bool(
            os.environ.get("PCR_NO_PEAK_SLA", "0") != "1"
            and shock_active
            and post_shift_phase_signal <= 0.0
            and late_recovery_phase_signal <= 0.0
            and peak_sla_window_critical > 0
            and (critical_pressure >= 0.16 or pcr_backlog >= 2.0)
        )

        if not candidates:
            # Shadow price signal: if no candidates because ICU is full
            # (high occupancy + queue waiting), signal scarcity, not idleness.
            for u in pi_by_unit.keys():
                if occ_by_unit.get(u, 0.0) > 0.85 and len(queue) > 0:
                    signal = 1.5 + 0.02 * len(queue)
                else:
                    signal = 0.8
                pi_by_unit[u] = ewma_shadow_price(pi_by_unit[u], signal=signal, gamma=shadow_cfg.gamma)
            # Count unserved criticals this tick
            unserved_criticals_total += sum(
                1 for p in list(queue)[:5] if p.acuity_tier == AcuityTier.critical
            )
            if collect_timeseries:
                timeseries["hour"].append(hour)
                timeseries["occupancy_by_unit"].append(occ_by_unit.copy())
                timeseries["queue_depth"].append(float(len(queue)))
                timeseries["arrivals"].append(n_arr)
                timeseries["deaths_averted_cumulative"].append(float(deaths_averted_proxy))
                timeseries["shadow_prices"].append({u: pi_by_unit[u] for u in pi_by_unit})
                timeseries["bandit_weights"].append([1.0, 0.0, 0.0, 0.0])
                timeseries["bandit_weight_idx"].append(-1)
                timeseries["bandit_reward"].append(0.0)
                timeseries["mix_adaptive"].append(0.0)
                timeseries["mix_fixed"].append(0.0)
                timeseries["mix_pcr_first"].append(0.0)
                timeseries["critical_pressure"].append(float(critical_pressure))
                timeseries["pcr_backlog"].append(float(pcr_backlog))
                timeseries["assigned_pcr_patients"].append(0.0)
                timeseries["assignments_this_tick"].append(0)
                timeseries["served_critical_wait"].append(0.0)
                timeseries["served_critical_count"].append(0)
                timeseries["critical_arrivals_count"].append(int(critical_arrivals_this_tick))
                timeseries["critical_served_within_2h_count"].append(0)
                timeseries["critical_served_within_4h_count"].append(0)
                timeseries["overtime_tick"].append(float(overtime_this_tick))
                timeseries["schedule_phase"].append(
                    phase_names[hour] if hour < len(phase_names) else "stationary"
                )
                timeseries["arrival_multiplier"].append(float(phase_multiplier))
                timeseries["resource_fraction"].append(float(phase_resource_fraction))
                timeseries["los_multiplier"].append(float(phase_los_multiplier))
                timeseries["post_shift_signal"].append(float(post_shift_phase_signal))
                timeseries["late_recovery_signal"].append(float(late_recovery_phase_signal))
            continue

        # Compute ETA proxy and resilience maps for pruning
        eta_scores: Dict[Tuple[str, str], float] = {}
        resilience = {r.rid: r.resilience_rank for r in free_resources}
        for p, r in candidates:
            eta_scores[(p.pid, r.rid)] = compute_delay(p, r, state)

        occ_avg = state.occupancy_avg()
        K = adaptive_K(occ_avg, pts_list[0].acuity_tier.value if pts_list else "serious")
        pruned_pairs = prune_candidates(
            [p.pid for p in pts_list],
            [r.rid for r in free_resources],
            eta_scores,
            resilience,
            K_eta=max(4, K // 2),
            K_res=max(4, K // 2),
        )
        # Index maps
        pid_to_p = {p.pid: p for p in pts_list}
        rid_to_r = {r.rid: r for r in free_resources}
        pairs = [
            (pid_to_p[pid], rid_to_r[rid])
            for pid, rid in pruned_pairs
            if pid in pid_to_p and rid in rid_to_r
        ]
        if peak_sla_mode and free_resources:
            pair_keys = {(p.pid, r.rid) for p, r in pairs}
            critical_peak_patients: List[Patient] = []
            for patient in pts_list:
                if patient.acuity_tier != AcuityTier.critical:
                    continue
                wait_h = float(hour - patient_arrival_time.get(patient.pid, hour))
                if 0.5 <= wait_h <= 4.5:
                    critical_peak_patients.append(patient)
            for patient in critical_peak_patients:
                for resource in free_resources:
                    key = (patient.pid, resource.rid)
                    if key not in eta_scores or key in pair_keys:
                        continue
                    pairs.append((patient, resource))
                    pair_keys.add(key)
        if not pairs:
            # No valid pairs after pruning — if occupancy is high, signal scarcity
            for u in pi_by_unit.keys():
                if occ_by_unit.get(u, 0.0) > 0.85 and len(queue) > 0:
                    signal = 1.5 + 0.02 * len(queue)
                else:
                    signal = 0.9
                pi_by_unit[u] = ewma_shadow_price(pi_by_unit[u], signal=signal, gamma=shadow_cfg.gamma)
            unserved_criticals_total += sum(
                1 for p in list(queue)[:5] if p.acuity_tier == AcuityTier.critical
            )
            if collect_timeseries:
                timeseries["hour"].append(hour)
                timeseries["occupancy_by_unit"].append(occ_by_unit.copy())
                timeseries["queue_depth"].append(float(len(queue)))
                timeseries["arrivals"].append(n_arr)
                timeseries["deaths_averted_cumulative"].append(float(deaths_averted_proxy))
                timeseries["shadow_prices"].append({u: pi_by_unit[u] for u in pi_by_unit})
                timeseries["bandit_weights"].append([1.0, 0.0, 0.0, 0.0])
                timeseries["bandit_weight_idx"].append(-1)
                timeseries["bandit_reward"].append(0.0)
                timeseries["mix_adaptive"].append(0.0)
                timeseries["mix_fixed"].append(0.0)
                timeseries["mix_pcr_first"].append(0.0)
                timeseries["critical_pressure"].append(float(critical_pressure))
                timeseries["pcr_backlog"].append(float(pcr_backlog))
                timeseries["assigned_pcr_patients"].append(0.0)
                timeseries["assignments_this_tick"].append(0)
                timeseries["served_critical_wait"].append(0.0)
                timeseries["served_critical_count"].append(0)
                timeseries["critical_arrivals_count"].append(int(critical_arrivals_this_tick))
                timeseries["critical_served_within_2h_count"].append(0)
                timeseries["critical_served_within_4h_count"].append(0)
                timeseries["overtime_tick"].append(float(overtime_this_tick))
                timeseries["schedule_phase"].append(
                    phase_names[hour] if hour < len(phase_names) else "stationary"
                )
                timeseries["arrival_multiplier"].append(float(phase_multiplier))
                timeseries["resource_fraction"].append(float(phase_resource_fraction))
                timeseries["los_multiplier"].append(float(phase_los_multiplier))
                timeseries["post_shift_signal"].append(float(post_shift_phase_signal))
                timeseries["late_recovery_signal"].append(float(late_recovery_phase_signal))
            continue

        # Cost matrix
        w = None
        policy_mix = None
        weight_idx = -1
        if policy is None:
            weight_idx, w, policy_mix = bandit.choose_weights(
                hour,
                occ_avg,
                state.arrival_rate,
                state.queue_depth,
                critical_pressure=critical_pressure,
                pcr_backlog=pcr_backlog,
                arrival_ratio=arrival_ratio,
                queue_growth=float(queue_growth),
                resource_fraction=float(phase_resource_fraction),
                los_multiplier=float(phase_los_multiplier),
                post_shift_phase=float(post_shift_phase_signal),
                late_recovery_phase=float(late_recovery_phase_signal),
            )
        prices = Prices(pi_by_unit=pi_by_unit)
        thr = ScoreThresholds(
            tau_mort=thresholds.tau_mort,
            theta=thresholds.theta,
            alpha=thresholds.alpha,
            w_pcr=float(os.environ.get("PCR_W_PCR", thresholds.w_pcr)),
        )
        costs = []
        pair_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if policy is None:
            adaptive_scores: List[float] = []
            fixed_scores: List[float] = []
            pcr_first_scores: List[float] = []
            for p, r in pairs:
                assert w is not None
                adaptive_context = {
                    "critical_pressure": float(critical_pressure),
                    "pcr_backlog": float(pcr_backlog),
                    "queue_depth": float(state.queue_depth),
                    "queue_wait_hours": float(hour - patient_arrival_time.get(p.pid, hour)),
                    "arrival_ratio": float(arrival_ratio),
                    "queue_growth": float(queue_growth),
                    "resource_fraction": float(phase_resource_fraction),
                    "los_multiplier": float(phase_los_multiplier),
                    "post_shift_phase": float(post_shift_phase_signal),
                    "late_recovery_phase": float(late_recovery_phase_signal),
                }
                s, comp = score_S(
                    p,
                    r,
                    state,
                    w,
                    thr,
                    models,
                    prices,
                    ops_cfg,
                    adaptive_context=adaptive_context,
                )
                fixed_s = bl.fixed_weights_cost(p, r, state, models, prices, thr, ops_cfg)
                pcr_first_s = bl.pcr_first_coco_cost(p, r, state, models, prices, thr, ops_cfg)
                adaptive_scores.append(float(s))
                fixed_scores.append(float(fixed_s))
                pcr_first_scores.append(float(pcr_first_s))
                pair_cache[(p.pid, r.rid)] = {
                    "adaptive_context": adaptive_context,
                    "comp": comp,
                    "adaptive_score_raw": float(s),
                    "fixed_score_raw": float(fixed_s),
                    "pcr_first_score_raw": float(pcr_first_s),
                }
            adaptive_norm = _normalize_cost_series(adaptive_scores)
            fixed_norm = _normalize_cost_series(fixed_scores)
            pcr_first_norm = _normalize_cost_series(pcr_first_scores)
            for idx_pair, (p, r) in enumerate(pairs):
                cache = pair_cache[(p.pid, r.rid)]
                assert policy_mix is not None
                mixed_score = (
                    policy_mix["adaptive"] * adaptive_norm[idx_pair]
                    + policy_mix["fixed"] * fixed_norm[idx_pair]
                    + policy_mix["pcr_first"] * pcr_first_norm[idx_pair]
                )
                if peak_sla_mode:
                    wait_h = float(cache["adaptive_context"]["queue_wait_hours"])
                    if p.acuity_tier == AcuityTier.critical:
                        near_2h = max(0.0, 1.0 - abs(wait_h - 2.0) / 0.95)
                        near_4h = max(0.0, 1.0 - abs(wait_h - 4.0) / 1.45)
                        imminent_2h = float(np.clip((wait_h - 0.75) / 1.25, 0.0, 1.0))
                        peak_guard_bonus = (
                            0.95
                            + 0.85 * float(critical_pressure)
                            + 0.08 * float(min(12.0, pcr_backlog))
                        ) * (0.85 * near_2h + 0.55 * near_4h + 0.35 * imminent_2h)
                        stale_overdue_drag = 0.12 * max(0.0, wait_h - 5.5)
                        mixed_score -= peak_guard_bonus
                        mixed_score += stale_overdue_drag
                    elif critical_pressure >= 0.20:
                        noncritical_guard_penalty = (
                            0.40
                            + 0.55 * float(critical_pressure)
                            + 0.04 * float(min(10.0, pcr_backlog))
                        ) * (0.60 + 0.40 * float(np.clip(1.0 - wait_h / 3.0, 0.0, 1.0)))
                        mixed_score += noncritical_guard_penalty
                if _CRIT_TURNOVER_W > 0.0 and p.acuity_tier == AcuityTier.critical:
                    # Short-LOS criticals freed beds faster -> next critical served
                    # sooner. Tie-breaker on the normalized scale (survives the mix).
                    los_h = float(cache["comp"].get("los_mean", 48.0))
                    los_norm = float(np.clip(los_h / 168.0, 0.0, 1.0))  # 7-day reference
                    mixed_score -= _CRIT_TURNOVER_W * (1.0 - los_norm)
                cache["score"] = float(mixed_score)
                costs.append(float(mixed_score))
        else:
            for p, r in pairs:
                if policy == "utility_only":
                    s = bl.utility_only_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "mbph":
                    s = bl.mbph_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "spt":
                    s = bl.shortest_los_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "acuity_fcfs":
                    s = bl.acuity_fcfs_cost(p, r, state, models, prices, thr, ops_cfg, arrival_time=patient_arrival_time.get(p.pid, hour))
                elif policy == "fixed_weights":
                    s = bl.fixed_weights_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "dynamic_priority":
                    s = bl.dynamic_priority_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "pcr_first_coco":
                    s = bl.pcr_first_coco_cost(p, r, state, models, prices, thr, ops_cfg)
                else:
                    raise ValueError(f"Unknown baseline policy: {policy}")
                costs.append(float(s))
        # Build rectangular matrix n_patients x n_resources for subset
        p_ids = sorted({p.pid for p, _ in pairs})
        r_ids = sorted({r.rid for _, r in pairs})
        p_index = {pid: i for i, pid in enumerate(p_ids)}
        r_index = {rid: j for j, rid in enumerate(r_ids)}
        C = np.full((len(p_ids), len(r_ids)), fill_value=1e6, dtype=float)
        for (p, r), s in zip(pairs, costs):
            C[p_index[p.pid], r_index[r.rid]] = s

        assignment, total_cost = assign_microbatch(C)

        # Apply assignments: remove served patients and update metrics
        served_patients: List[str] = []
        assigned_pcr_patients = 0.0
        served_critical_wait_sum = 0.0
        served_critical_count = 0
        served_critical_within_2h_count = 0
        served_critical_within_4h_count = 0
        for i, j in enumerate(assignment):
            if j == -1:
                continue
            if C[i, j] >= 1e5:
                continue
            pid = p_ids[i]
            rid = r_ids[j]
            p = pid_to_p[pid]
            r = rid_to_r[rid]

            # Compute components again for logging
            if policy is None:
                cache = pair_cache[(pid, rid)]
                score = float(cache["score"])
                comp = dict(cache["comp"])
                comp["adaptive_score_raw"] = float(cache["adaptive_score_raw"])
                comp["fixed_score_raw"] = float(cache["fixed_score_raw"])
                comp["pcr_first_score_raw"] = float(cache["pcr_first_score_raw"])
                comp["mix_adaptive"] = float(policy_mix["adaptive"]) if policy_mix else 0.0
                comp["mix_fixed"] = float(policy_mix["fixed"]) if policy_mix else 0.0
                comp["mix_pcr_first"] = float(policy_mix["pcr_first"]) if policy_mix else 0.0
            else:
                # For baselines, compute score using baseline cost function (for consistency)
                if policy == "utility_only":
                    score = bl.utility_only_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "mbph":
                    score = bl.mbph_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "spt":
                    score = bl.shortest_los_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "acuity_fcfs":
                    score = bl.acuity_fcfs_cost(p, r, state, models, prices, thr, ops_cfg, arrival_time=patient_arrival_time.get(pid, hour))
                elif policy == "fixed_weights":
                    score = bl.fixed_weights_cost(p, r, state, models, prices, thr, ops_cfg)
                elif policy == "pcr_first_coco":
                    score = bl.pcr_first_coco_cost(p, r, state, models, prices, thr, ops_cfg)
                else:
                    score = 0.0
                # Compute components using utility-only equivalent weights for analysis
                _, comp = score_S(p, r, state, (1.0, 0.0, 0.0, 0.0), thr, models, prices, ops_cfg)
            du = max(0.0, -comp["f1"])  # deaths averted proxy
            deaths_averted_proxy += du
            assigned_pcr_patients += float(comp.get("active_pcr", 0.0))

            # Occupancy LOS uses the real-stay model (trace) / internal model —
            # keeps dynamics fair across all policies so PCR-COCO's advantage
            # comes from scoring, even when scoring uses predicted LOS.
            los_sampled = float(occupancy_los.predict_mean(p, r))
            # Residual-LOS occupancy: bed held for the residual stay
            # after the decision epoch, not the full LOS. Trace patients only;
            # synthetic warm-up keep their fallback duration.
            if _res_on and (TRACE_LOS_KEY in p.features):
                los_sampled = to_residual(los_sampled, _res_tdec, _res_opt, _res_floor)

            # Compute wait time
            wait_hours = float(hour - patient_arrival_time.get(pid, hour))
            if p.acuity_tier == AcuityTier.critical:
                served_criticals += 1
                wait_times_critical.append(wait_hours)
                served_critical_wait_sum += wait_hours
                served_critical_count += 1
                if wait_hours <= 2.0:
                    critical_served_within_2h += 1
                    served_critical_within_2h_count += 1
                if wait_hours <= 4.0:
                    critical_served_within_4h += 1
                    served_critical_within_4h_count += 1

            # P4 subgroup logger (env-gated, in-process): all served patients,
            # tagged with age, gender, served-within-4h, wait, and acuity tier.
            # pid+group appended (R1 #3/#4, ICU-type / admission-type stratified
            # check): backward-compatible, existing consumers index r[0..4].
            if os.environ.get("PCR_LOG_PATIENT_OUTCOMES") == "1":
                _PATIENT_LOG.append((
                    float(p.features.get("age", 65.0)),
                    float(p.features.get("gender_numeric", 0.5)),
                    1.0 if wait_hours <= 4.0 else 0.0,
                    float(wait_hours),
                    p.acuity_tier.value,
                    p.pid,
                    p.group or "unknown",
                ))

            # Track wait by group
            grp = p.group or "unknown"
            wait_times_by_group[grp].append(wait_hours)

            served_patients.append(pid)
            all_served_pids.add(pid)  # Track globally

            # Create active assignment
            active_assignments.append(
                ActiveAssignment(
                    pid=pid,
                    rid=rid,
                    unit=r.unit,
                    remaining_los=float(max(1.0, los_sampled * phase_los_multiplier)),
                )
            )
            busy_resources.add(rid)

            logger.log(
                {
                    "t": hour,
                    "pid": pid,
                    "rid": rid,
                    "unit": r.unit,
                    "score": score,
                    "components": comp,
                    "weights": (w if policy is None else policy),
                    "policy_mix": (policy_mix if policy is None else None),
                    "weight_idx": weight_idx if policy is None else None,
                    "los_sampled": los_sampled,
                    "wait_hours": wait_hours,
                }
            )

        # Remove served from queue
        tick_assignments_count = len(served_patients)
        queue = deque([p for p in queue if p.pid not in served_patients])
        queue_depth_next = float(len(queue))
        queue_snapshot = list(queue)
        critical_overdue_2h = sum(
            1
            for p in queue_snapshot
            if p.acuity_tier == AcuityTier.critical
            and float(hour - patient_arrival_time.get(p.pid, hour)) >= 2.0
        )
        critical_overdue_4h = sum(
            1
            for p in queue_snapshot
            if p.acuity_tier == AcuityTier.critical
            and float(hour - patient_arrival_time.get(p.pid, hour)) >= 4.0
        )
        scaled_deadline_miss = float(
            np.log1p(1.6 * float(critical_overdue_2h) + 2.4 * float(critical_overdue_4h))
        )

        # Unserved criticals this tick
        unserved_this_tick = sum(1 for p in queue_snapshot[:5] if p.acuity_tier == AcuityTier.critical)
        unserved_criticals_total += unserved_this_tick
        critical_pressure_next, pcr_backlog_next = _critical_queue_pressure(
            queue, patient_arrival_time, hour, head_size=max(batch_size, 8)
        )

        # Equity gap this tick
        equity_gap_this_tick = _equity_gap(wait_times_by_group)
        avg_served_critical_wait = (
            served_critical_wait_sum / served_critical_count if served_critical_count else 0.0
        )

        # Per-tick deltas for reward
        delta_deaths_averted = deaths_averted_proxy - deaths_averted_prev
        delta_overtime = overtime_this_tick

        # Reward estimation for bandit (per-tick deltas)
        if policy is None:
            switched = 1.0 if prev_weight_idx >= 0 and weight_idx != prev_weight_idx else 0.0
            scaled_unserved = min(5.0, float(unserved_this_tick))
            scaled_overtime = float(np.log1p(max(0.0, delta_overtime)))
            scaled_wait = float(np.log1p(max(0.0, avg_served_critical_wait)))
            scaled_backlog = float(np.log1p(max(0.0, pcr_backlog_next)))
            timely_served = (
                1.8 * float(served_critical_within_2h_count)
                + 0.6
                * float(max(0, served_critical_within_4h_count - served_critical_within_2h_count))
            )
            capacity_shock = max(0.0, 1.0 - float(phase_resource_fraction))
            los_stretch = max(0.0, float(phase_los_multiplier) - 1.0)
            arrival_surge = max(0.0, float(arrival_ratio) - 1.0)
            shock_strength = min(
                2.5,
                1.35 * capacity_shock
                + 0.95 * los_stretch
                + 0.75 * arrival_surge
                + 0.10 * min(4.0, float(queue_growth)),
            )
            reward = (
                bandit_cfg.reward_deaths_weight * delta_deaths_averted
                + bandit_cfg.reward_timely_weight * (1.0 + 0.5 * shock_strength) * timely_served
                - bandit_cfg.reward_wait_weight * (1.0 + 0.80 * shock_strength) * scaled_wait
                - bandit_cfg.reward_overtime_weight * (1.0 + 0.45 * shock_strength) * scaled_overtime
                - bandit_cfg.reward_backlog_weight * (1.0 + 0.90 * shock_strength) * scaled_backlog
                - bandit_cfg.switch_penalty_weight * switched
            )
            bandit.update(
                hour,
                occ_avg,
                state.arrival_rate,
                state.queue_depth,
                critical_pressure,
                pcr_backlog,
                float(arrival_ratio),
                float(queue_growth),
                float(phase_resource_fraction),
                float(phase_los_multiplier),
                float(post_shift_phase_signal),
                float(late_recovery_phase_signal),
                weight_idx,
                float(reward),
            )
            prev_weight_idx = weight_idx
        else:
            reward = 0.0

        # Update prev values
        deaths_averted_prev = deaths_averted_proxy
        overtime_prev = overtime_this_tick

        # Update shadow prices: signal from occupancy, queue, and free capacity
        for u in pi_by_unit.keys():
            free_cap = 1.0 - occ_by_unit[u]
            signal = 0.8 + 0.6 * occ_by_unit[u] + 0.02 * len(queue) - 0.1 * free_cap
            pi_by_unit[u] = ewma_shadow_price(pi_by_unit[u], signal=signal, gamma=shadow_cfg.gamma)

        # Collect timeseries snapshot
        if collect_timeseries:
            timeseries["hour"].append(hour)
            timeseries["occupancy_by_unit"].append(occ_by_unit.copy())
            timeseries["queue_depth"].append(float(len(queue)))
            timeseries["arrivals"].append(n_arr)
            timeseries["deaths_averted_cumulative"].append(float(deaths_averted_proxy))
            timeseries["shadow_prices"].append({u: pi_by_unit[u] for u in pi_by_unit})
            timeseries["bandit_weights"].append(
                list(w) if (policy is None and w is not None) else [1.0, 0.0, 0.0, 0.0]
            )
            timeseries["bandit_weight_idx"].append(weight_idx if policy is None else -1)
            timeseries["bandit_reward"].append(float(reward))
            timeseries["mix_adaptive"].append(float(policy_mix["adaptive"]) if policy_mix else 0.0)
            timeseries["mix_fixed"].append(float(policy_mix["fixed"]) if policy_mix else 0.0)
            timeseries["mix_pcr_first"].append(
                float(policy_mix["pcr_first"]) if policy_mix else 0.0
            )
            timeseries["critical_pressure"].append(float(critical_pressure))
            timeseries["pcr_backlog"].append(float(pcr_backlog))
            timeseries["assigned_pcr_patients"].append(float(assigned_pcr_patients))
            timeseries["assignments_this_tick"].append(tick_assignments_count)
            timeseries["served_critical_wait"].append(float(avg_served_critical_wait))
            timeseries["served_critical_count"].append(int(served_critical_count))
            timeseries["critical_arrivals_count"].append(int(critical_arrivals_this_tick))
            timeseries["critical_served_within_2h_count"].append(
                int(served_critical_within_2h_count)
            )
            timeseries["critical_served_within_4h_count"].append(
                int(served_critical_within_4h_count)
            )
            timeseries["overtime_tick"].append(float(overtime_this_tick))
            timeseries["schedule_phase"].append(
                phase_names[hour] if hour < len(phase_names) else "stationary"
            )
            timeseries["arrival_multiplier"].append(float(phase_multiplier))
            timeseries["resource_fraction"].append(float(phase_resource_fraction))
            timeseries["los_multiplier"].append(float(phase_los_multiplier))
            timeseries["post_shift_signal"].append(float(post_shift_phase_signal))
            timeseries["late_recovery_signal"].append(float(late_recovery_phase_signal))

        prev_queue_depth = float(state.queue_depth)

    # Final metrics computation
    occ_vals = list(occ_by_unit.values())
    occ_var = float(np.var(occ_vals)) if occ_vals else 0.0

    # avg_wait_critical: average wait of criticals who were assigned
    avg_wait_critical = float(np.mean(wait_times_critical)) if wait_times_critical else 0.0

    # equity_gini: computed over group-level mean waits for groups with at least one assignment
    group_means = [np.mean(ws) for ws in wait_times_by_group.values() if len(ws) > 0]
    equity_gini = float(_gini(group_means)) if group_means else 0.0

    # Throughput metrics
    total_patients_served = len(all_served_pids)
    avg_patients_per_hour = total_patients_served / max(hours, 1)
    final_queue_size = len(queue)

    # Actual utilization: time-averaged fraction of busy resources
    total_capacity = len(resources)
    if collect_timeseries and timeseries.get("occupancy_by_unit"):
        all_occ = [
            np.mean(list(snap.values()))
            for snap in timeseries["occupancy_by_unit"]
        ]
        actual_utilization = float(np.mean(all_occ)) if all_occ else 0.0
    else:
        # Final snapshot as fallback
        actual_utilization = float(np.mean(occ_vals)) if occ_vals else 0.0

    metrics: Dict[str, Any] = {
        "deaths_averted_proxy": float(deaths_averted_proxy),
        "avg_wait_critical": float(avg_wait_critical),
        "equity_gini": float(equity_gini),
        "overtime_proxy": float(overtime_proxy),
        "occ_var": float(occ_var),
        "total_patients_served": int(total_patients_served),
        "avg_patients_per_hour": float(avg_patients_per_hour),
        "final_queue_size": int(final_queue_size),
        "served_criticals": int(served_criticals),
        "critical_served_within_2h": int(critical_served_within_2h),
        "critical_served_within_4h": int(critical_served_within_4h),
        "critical_served_within_2h_rate": (
            float(critical_served_within_2h) / float(critical_arrivals_total)
            if critical_arrivals_total > 0
            else 0.0
        ),
        "critical_served_within_4h_rate": (
            float(critical_served_within_4h) / float(critical_arrivals_total)
            if critical_arrivals_total > 0
            else 0.0
        ),
        "actual_utilization": float(actual_utilization),
        "total_resources": int(total_capacity),
    }
    if schedule is not None:
        metrics.update(_schedule_metrics(timeseries, phase_names))
        metrics["schedule_name"] = str(schedule.name)
    if collect_timeseries:
        metrics["_timeseries"] = timeseries
    logger.log({"metrics": {k: v for k, v in metrics.items() if k != "_timeseries"}})
    return metrics


def _gini(x: List[float]) -> float:
    if not x:
        return 0.0
    arr = np.array(x, dtype=float)
    arr = np.abs(arr)
    if np.all(arr == 0):
        return 0.0
    arr.sort()
    n = arr.size
    cum = np.cumsum(arr)
    g = (n + 1 - 2 * np.sum(cum) / cum[-1]) / n
    return float(g)


def _equity_gap(wait_times: Dict[str, List[float]]) -> float:
    means = [np.mean(v) for v in wait_times.values() if v]
    if not means:
        return 0.0
    return float(max(means) - min(means))
