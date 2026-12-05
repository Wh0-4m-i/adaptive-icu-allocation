"""Multi-seed experiment runner with publishable statistics and diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import BanditConfig, CalibrationConfig, OpsConfig, PCRThresholds, ShadowPriceConfig
from .logging_utils import JSONLogger
from .models import (
    ConstantLOSModel,
    LOSModel,
    init_predictors,
    predictor_backend,
    reset_predictors,
)
from .simulator import (
    LOAD_REGIMES,
    StressConfig,
    resolve_load_schedule,
    resolve_load_schedule_family,
    run_simulation,
)


@dataclass
class ExperimentResult:
    """Result of a multi-seed experiment run."""

    policy: str
    load_regime: str
    n_seeds: int
    metrics_per_seed: List[Dict[str, float]]
    diagnostics_per_seed: List[Dict[str, float]] = field(default_factory=list)
    mean: Dict[str, float] = field(default_factory=dict)
    std: Dict[str, float] = field(default_factory=dict)
    ci_lower: Dict[str, float] = field(default_factory=dict)
    ci_upper: Dict[str, float] = field(default_factory=dict)
    diagnostics_mean: Dict[str, float] = field(default_factory=dict)
    diagnostics_std: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    metric_keys: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExperimentSpec:
    """Runtime settings for a baseline or ablation."""

    label: str
    runtime_policy: Optional[str]
    thresholds: PCRThresholds = field(default_factory=PCRThresholds)
    bandit_cfg: BanditConfig = field(default_factory=BanditConfig)
    los_model_factory: Optional[Callable[[int], LOSModel]] = None


KPI_KEYS = [
    "deaths_averted_proxy",
    "avg_wait_critical",
    "equity_gini",
    "overtime_proxy",
    "total_patients_served",
    "served_criticals",
    "critical_served_within_2h_rate",
    "critical_served_within_4h_rate",
    "actual_utilization",
]

SHIFT_KPI_KEYS = [
    "peak_avg_wait_critical",
    "peak_overtime_avg",
    "peak_overload_auc",
    "peak_queue_depth_avg",
    "peak_served_criticals",
    "peak_cs_2h_rate",
    "peak_cs_4h_rate",
    "post_shift_avg_wait_critical",
    "post_shift_overtime_avg",
    "post_shift_overload_auc",
    "post_shift_cs_2h_rate",
    "post_shift_cs_4h_rate",
    "recovery_avg_wait_critical",
    "recovery_overload_auc",
    "recovery_cs_2h_rate",
    "recovery_cs_4h_rate",
    "recovery_hours",
    "critical_backlog_hours",
    "worst_shock_avg_wait_critical",
    "worst_shock_overload_auc",
    "worst_shock_cs_2h_rate",
    "worst_shock_cs_4h_rate",
    "last_shock_avg_wait_critical",
    "last_shock_overload_auc",
    "last_shock_cs_2h_rate",
    "last_shock_cs_4h_rate",
    "late_recovery_avg_wait_critical",
    "late_recovery_overload_auc",
    "late_recovery_cs_2h_rate",
    "late_recovery_cs_4h_rate",
]

DIAGNOSTIC_KEYS = [
    "n_decisions",
    "pcr_activation_rate",
    "avg_f2_penalty",
    "avg_f3_coco",
    "avg_adaptive_bonus",
    "avg_mbph",
    "avg_bandit_weight_idx",
    "bandit_switch_rate",
    "bandit_unique_arms",
    "avg_bandit_reward",
    "avg_mix_adaptive",
    "avg_mix_fixed",
    "avg_mix_pcr_first",
    "avg_critical_pressure",
    "avg_pcr_backlog",
    "avg_assigned_pcr_patients",
    "avg_post_shift_signal",
    "avg_late_recovery_signal",
]

METRIC_DIRECTIONS = {
    "deaths_averted_proxy": "higher",
    "avg_wait_critical": "lower",
    "equity_gini": "lower",
    "overtime_proxy": "lower",
    "total_patients_served": "higher",
    "served_criticals": "higher",
    "critical_served_within_2h_rate": "higher",
    "critical_served_within_4h_rate": "higher",
    "actual_utilization": "higher",
    "peak_avg_wait_critical": "lower",
    "peak_overtime_avg": "lower",
    "peak_overload_auc": "lower",
    "peak_queue_depth_avg": "lower",
    "peak_served_criticals": "higher",
    "peak_cs_2h_rate": "higher",
    "peak_cs_4h_rate": "higher",
    "post_shift_avg_wait_critical": "lower",
    "post_shift_overtime_avg": "lower",
    "post_shift_overload_auc": "lower",
    "post_shift_cs_2h_rate": "higher",
    "post_shift_cs_4h_rate": "higher",
    "recovery_avg_wait_critical": "lower",
    "recovery_overload_auc": "lower",
    "recovery_cs_2h_rate": "higher",
    "recovery_cs_4h_rate": "higher",
    "recovery_hours": "lower",
    "critical_backlog_hours": "lower",
    "worst_shock_avg_wait_critical": "lower",
    "worst_shock_overload_auc": "lower",
    "worst_shock_cs_2h_rate": "higher",
    "worst_shock_cs_4h_rate": "higher",
    "last_shock_avg_wait_critical": "lower",
    "last_shock_overload_auc": "lower",
    "last_shock_cs_2h_rate": "higher",
    "last_shock_cs_4h_rate": "higher",
    "late_recovery_avg_wait_critical": "lower",
    "late_recovery_overload_auc": "lower",
    "late_recovery_cs_2h_rate": "higher",
    "late_recovery_cs_4h_rate": "higher",
}


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Compute a percentile bootstrap confidence interval for the mean."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    means = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        means[i] = float(np.mean(values[idx]))
    alpha = (1 - ci) / 2
    lo = float(np.percentile(means, 100 * alpha))
    hi = float(np.percentile(means, 100 * (1 - alpha)))
    return float(np.mean(values)), lo, hi


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Paired percentile bootstrap CI for mean(a - b)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(diff, n_resamples=n_resamples, ci=ci, seed=seed)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size for paired samples."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if diff.size < 2:
        return 0.0
    denom = float(np.std(diff, ddof=1))
    if denom < 1e-12:
        return 0.0
    return float(np.mean(diff) / denom)


def cohens_d_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Bootstrap CI for Cohen's d."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    ds = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        ds[i] = cohens_d(a[idx], b[idx])
    alpha = (1 - ci) / 2
    lo = float(np.percentile(ds, 100 * alpha))
    hi = float(np.percentile(ds, 100 * (1 - alpha)))
    return float(cohens_d(a, b)), lo, hi


def paired_permutation_pvalue(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 20_000,
    seed: int = 0,
) -> float:
    """Two-sided paired sign-flip permutation p-value on mean difference."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if diff.size == 0 or np.allclose(diff, 0.0):
        return 1.0

    observed = float(abs(np.mean(diff)))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, diff.size))
    perm_means = np.mean(signs * diff, axis=1)
    extreme = int(np.count_nonzero(np.abs(perm_means) >= observed))
    return float((extreme + 1) / (n_resamples + 1))


def holm_bonferroni(
    p_values: List[float], alpha: float = 0.05
) -> Tuple[List[bool], List[float]]:
    """Return Holm-Bonferroni reject flags and adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    reject = [False] * m
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adjusted_p = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, adjusted_p)
        adjusted[orig_idx] = running_max
    for idx, adj_p in enumerate(adjusted):
        reject[idx] = adj_p <= alpha
    return reject, adjusted


def resolve_experiment_spec(policy: Optional[str]) -> ExperimentSpec:
    """Map a label from CLI to a runtime experiment configuration."""
    name = (policy or "pcr_coco").strip().lower()
    if name == "pcr_coco":
        return ExperimentSpec(label="pcr_coco", runtime_policy=None)
    if name in {
        "utility_only",
        "mbph",
        "spt",
        "acuity_fcfs",
        "fixed_weights",
        "pcr_first_coco",
    }:
        return ExperimentSpec(label=name, runtime_policy=name)
    if name == "no_bandit":
        return ExperimentSpec(label="no_bandit", runtime_policy="fixed_weights")
    if name == "no_pcr":
        thr = PCRThresholds()
        thr.theta = 1.1
        thr.w_pcr = 0.0
        bandit_cfg = BanditConfig()
        bandit_cfg.reward_backlog_weight = 0.0
        return ExperimentSpec(
            label="no_pcr",
            runtime_policy=None,
            thresholds=thr,
            bandit_cfg=bandit_cfg,
        )
    if name == "no_los":
        return ExperimentSpec(
            label="no_los",
            runtime_policy=None,
            los_model_factory=lambda seed: ConstantLOSModel(hours=24.0),
        )
    if name == "no_pcr_no_los":
        thr = PCRThresholds()
        thr.theta = 1.1
        thr.w_pcr = 0.0
        bandit_cfg = BanditConfig()
        bandit_cfg.reward_backlog_weight = 0.0
        return ExperimentSpec(
            label="no_pcr_no_los",
            runtime_policy=None,
            thresholds=thr,
            bandit_cfg=bandit_cfg,
            los_model_factory=lambda seed: ConstantLOSModel(hours=24.0),
        )
    # --- Ablation variants ---
    if name == "no_coco":
        # Zero out w3 (COCO) from every arm in the weight library
        bandit_cfg = BanditConfig()
        bandit_cfg.weight_library = [
            (w1, w2, 0.0, w4) for w1, w2, _, w4 in bandit_cfg.weight_library
        ]
        return ExperimentSpec(
            label="no_coco",
            runtime_policy=None,
            bandit_cfg=bandit_cfg,
        )
    if name == "no_pcr_no_coco":
        # Zero out both w2 (PCR) and w3 (COCO); keep utility + ops with bandit
        thr = PCRThresholds()
        thr.theta = 1.1
        thr.w_pcr = 0.0
        bandit_cfg = BanditConfig()
        bandit_cfg.weight_library = [
            (w1, 0.0, 0.0, w4) for w1, _, _, w4 in bandit_cfg.weight_library
        ]
        bandit_cfg.reward_backlog_weight = 0.0
        return ExperimentSpec(
            label="no_pcr_no_coco",
            runtime_policy=None,
            thresholds=thr,
            bandit_cfg=bandit_cfg,
        )
    raise ValueError(f"Unknown experiment policy/variant: {policy}")


def _summarize_seed(
    logger: JSONLogger,
    metrics: Dict[str, Any],
) -> Dict[str, float]:
    records = logger.buffer()
    n_decisions = 0
    sum_active = 0.0
    sum_f2 = 0.0
    sum_f3 = 0.0
    sum_adaptive = 0.0
    sum_mbph = 0.0
    for line in records:
        try:
            payload = json.loads(line)
        except Exception:
            continue
        components = payload.get("components")
        if not components:
            continue
        n_decisions += 1
        sum_active += float(components.get("active_pcr", 0.0))
        sum_f2 += float(components.get("f2", 0.0))
        sum_f3 += float(components.get("f3", 0.0))
        sum_adaptive += float(components.get("adaptive_bonus", 0.0))
        sum_mbph += float(components.get("MBPH", 0.0))

    timeseries = metrics.get("_timeseries", {}) or {}
    arm_history = [int(v) for v in timeseries.get("bandit_weight_idx", []) if int(v) >= 0]
    switch_rate = 0.0
    if len(arm_history) > 1:
        switches = sum(1 for a, b in zip(arm_history[:-1], arm_history[1:]) if a != b)
        switch_rate = float(switches / max(1, len(arm_history) - 1))

    return {
        "n_decisions": float(n_decisions),
        "pcr_activation_rate": float(sum_active / n_decisions) if n_decisions else 0.0,
        "avg_f2_penalty": float(sum_f2 / n_decisions) if n_decisions else 0.0,
        "avg_f3_coco": float(sum_f3 / n_decisions) if n_decisions else 0.0,
        "avg_adaptive_bonus": float(sum_adaptive / n_decisions) if n_decisions else 0.0,
        "avg_mbph": float(sum_mbph / n_decisions) if n_decisions else 0.0,
        "avg_bandit_weight_idx": float(np.mean(arm_history)) if arm_history else -1.0,
        "bandit_switch_rate": switch_rate,
        "bandit_unique_arms": float(len(set(arm_history))),
        "avg_bandit_reward": float(np.mean(timeseries.get("bandit_reward", []) or [0.0])),
        "avg_mix_adaptive": float(np.mean(timeseries.get("mix_adaptive", []) or [0.0])),
        "avg_mix_fixed": float(np.mean(timeseries.get("mix_fixed", []) or [0.0])),
        "avg_mix_pcr_first": float(np.mean(timeseries.get("mix_pcr_first", []) or [0.0])),
        "avg_critical_pressure": float(np.mean(timeseries.get("critical_pressure", []) or [0.0])),
        "avg_pcr_backlog": float(np.mean(timeseries.get("pcr_backlog", []) or [0.0])),
        "avg_assigned_pcr_patients": float(
            np.mean(timeseries.get("assigned_pcr_patients", []) or [0.0])
        ),
        "avg_post_shift_signal": float(
            np.mean(timeseries.get("post_shift_signal", []) or [0.0])
        ),
        "avg_late_recovery_signal": float(
            np.mean(timeseries.get("late_recovery_signal", []) or [0.0])
        ),
    }


def _aggregate_summary(rows: List[Dict[str, float]], keys: List[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
    if not rows:
        return {}, {}
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for key in keys:
        values = np.array([float(row.get(key, 0.0)) for row in rows], dtype=float)
        mean[key] = float(np.mean(values))
        std[key] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return mean, std


def run_multi_seed(
    policy: Optional[str] = None,
    load_regime: str = "moderate",
    load_schedule: Optional[str] = None,
    load_schedule_family: Optional[str] = None,
    n_seeds: int = 25,
    base_seed: int = 1000,
    calibration: Optional[CalibrationConfig] = None,
    batch_size: int = 12,
    los_mode: str = "off",
    los_config_path: Optional[str] = None,
    los_artifacts_dir: Optional[str] = None,
) -> ExperimentResult:
    """Run simulation across multiple seeds for one policy/variant."""
    spec = resolve_experiment_spec(policy)
    lr = LOAD_REGIMES.get(load_regime, LOAD_REGIMES["moderate"])
    stress = StressConfig(arrival_multiplier=lr.arrival_multiplier)
    if load_schedule and load_schedule_family:
        raise ValueError("Specify either load_schedule or load_schedule_family, not both.")

    schedule_family_members = resolve_load_schedule_family(load_schedule_family)
    schedules_to_run: List[Tuple[str | None, Any]] = []
    if schedule_family_members:
        for schedule_name in schedule_family_members:
            schedule_obj = resolve_load_schedule(schedule_name)
            if schedule_obj is None:
                raise ValueError(f"Unknown schedule in family '{load_schedule_family}': {schedule_name}")
            schedules_to_run.append((schedule_name, schedule_obj))
    else:
        schedules_to_run.append((load_schedule, resolve_load_schedule(load_schedule)))

    external_los_enabled = los_mode == "load" and bool(los_config_path) and bool(los_artifacts_dir)
    los_backend_name = "internal"
    if external_los_enabled:
        init_predictors(los_config_path, los_artifacts_dir)
        los_backend_name = predictor_backend()
    else:
        reset_predictors()

    all_metrics: List[Dict[str, float]] = []
    all_diagnostics: List[Dict[str, float]] = []
    metric_keys: List[str] = []
    try:
        for i in range(n_seeds):
            seed = base_seed + i
            seed_metrics_rows: List[Dict[str, float]] = []
            seed_diagnostics_rows: List[Dict[str, float]] = []

            for schedule_idx, (_, schedule_obj) in enumerate(schedules_to_run):
                run_seed = seed + schedule_idx * 1009
                los_model = (
                    spec.los_model_factory(run_seed + 1)
                    if spec.los_model_factory
                    else None
                )
                logger = JSONLogger()
                metrics = run_simulation(
                    hours=lr.hours,
                    seed=run_seed,
                    batch_size=batch_size,
                    policy=spec.runtime_policy,
                    stress=stress,
                    thresholds=spec.thresholds,
                    shadow_cfg=ShadowPriceConfig(),
                    ops_cfg=OpsConfig(),
                    bandit_cfg=spec.bandit_cfg,
                    logger=logger,
                    calibration=calibration,
                    los_model=los_model,
                    target_utilization=lr.target_utilization,
                    collect_timeseries=True,
                    load_schedule=schedule_obj,
                )
                seed_diagnostics_rows.append(_summarize_seed(logger, metrics))
                if not metric_keys:
                    extra_keys = [
                        key
                        for key in metrics.keys()
                        if key not in KPI_KEYS and key in SHIFT_KPI_KEYS
                    ]
                    metric_keys = KPI_KEYS + extra_keys
                metrics.pop("_timeseries", None)
                seed_metrics_rows.append({k: float(metrics.get(k, 0.0)) for k in metric_keys})

            if seed_metrics_rows:
                aggregated_seed_metrics = {
                    key: float(np.mean([row.get(key, 0.0) for row in seed_metrics_rows]))
                    for key in metric_keys
                }
                all_metrics.append(aggregated_seed_metrics)
            else:
                all_metrics.append({key: 0.0 for key in metric_keys})

            if seed_diagnostics_rows:
                aggregated_seed_diagnostics = {
                    key: float(np.mean([row.get(key, 0.0) for row in seed_diagnostics_rows]))
                    for key in DIAGNOSTIC_KEYS
                }
                all_diagnostics.append(aggregated_seed_diagnostics)
            else:
                all_diagnostics.append({key: 0.0 for key in DIAGNOSTIC_KEYS})
    finally:
        reset_predictors()

    result = ExperimentResult(
        policy=spec.label,
        load_regime=load_regime,
        n_seeds=n_seeds,
        metrics_per_seed=all_metrics,
        diagnostics_per_seed=all_diagnostics,
        metadata={
            "los_mode": los_mode,
            "external_los_enabled": bool(external_los_enabled and spec.los_model_factory is None),
            "los_backend": (
                "constant_ablation"
                if spec.los_model_factory is not None
                else los_backend_name
            ),
            "calibrated": bool(calibration and calibration.enabled),
            "load_schedule": load_schedule,
            "load_schedule_family": load_schedule_family,
            "schedule_family_members": [
                name for name, _ in schedules_to_run if name is not None
            ],
            "schedules_per_seed": int(len(schedules_to_run)),
        },
        metric_keys=metric_keys or KPI_KEYS.copy(),
    )
    for key in result.metric_keys:
        vals = np.array([m[key] for m in all_metrics], dtype=float)
        mean, lo, hi = bootstrap_ci(vals, seed=base_seed)
        result.mean[key] = mean
        result.std[key] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        result.ci_lower[key] = lo
        result.ci_upper[key] = hi

    result.diagnostics_mean, result.diagnostics_std = _aggregate_summary(
        all_diagnostics, DIAGNOSTIC_KEYS
    )
    return result


def compare_results(
    proposed: ExperimentResult,
    baseline: ExperimentResult,
) -> Dict[str, Any]:
    """Statistical comparison between proposed and baseline."""
    comparisons: Dict[str, Any] = {}
    raw_p_values: List[float] = []
    metric_keys = [key for key in proposed.metric_keys if key in baseline.metric_keys]

    for key in metric_keys:
        a = np.array([m[key] for m in proposed.metrics_per_seed], dtype=float)
        b = np.array([m[key] for m in baseline.metrics_per_seed], dtype=float)
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]

        diff_mean, diff_lo, diff_hi = paired_bootstrap_ci(a, b, seed=42)
        d_val, d_lo, d_hi = cohens_d_bootstrap_ci(a, b, seed=42)
        p_value = paired_permutation_pvalue(a, b, seed=42)
        raw_p_values.append(p_value)

        direction = METRIC_DIRECTIONS[key]
        tol = 1e-12
        proposed_better = diff_mean > tol if direction == "higher" else diff_mean < -tol

        comparisons[key] = {
            "proposed_mean": float(np.mean(a)),
            "baseline_mean": float(np.mean(b)),
            "diff_mean": float(diff_mean),
            "diff_ci": [float(diff_lo), float(diff_hi)],
            "cohens_d": float(d_val),
            "cohens_d_ci": [float(d_lo), float(d_hi)],
            "p_value": float(p_value),
            "direction": direction,
            "proposed_better": bool(proposed_better),
        }

    reject, adjusted = holm_bonferroni(raw_p_values)
    for key, reject_null, adj_p in zip(metric_keys, reject, adjusted):
        comparisons[key]["p_value_adj"] = float(adj_p)
        comparisons[key]["reject_null"] = bool(reject_null)

    return comparisons


def build_experiment_summary(
    results: Dict[str, ExperimentResult],
    comparisons: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a compact machine-readable summary for reporting."""
    policies = {}
    for name, result in results.items():
        policies[name] = {
            "mean": result.mean,
            "ci_lower": result.ci_lower,
            "ci_upper": result.ci_upper,
            "diagnostics_mean": result.diagnostics_mean,
            "metadata": result.metadata,
        }

    pairwise_summary: Dict[str, Any] = {}
    for baseline, stats in comparisons.items():
        wins: List[str] = []
        losses: List[str] = []
        for metric, metric_stats in stats.items():
            if not metric_stats.get("reject_null", False):
                continue
            if metric_stats.get("proposed_better", False):
                wins.append(metric)
            else:
                losses.append(metric)
        pairwise_summary[baseline] = {
            "wins": wins,
            "losses": losses,
        }

    rank_deaths = sorted(
        (
            (name, float(result.mean.get("deaths_averted_proxy", 0.0)))
            for name, result in results.items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    rank_wait = sorted(
        (
            (name, float(result.mean.get("avg_wait_critical", 0.0)))
            for name, result in results.items()
        ),
        key=lambda item: item[1],
    )
    return {
        "policies": policies,
        "pairwise_summary": pairwise_summary,
        "rankings": {
            "deaths_averted_proxy": rank_deaths,
            "avg_wait_critical": rank_wait,
        },
    }


def format_results_table(result: ExperimentResult) -> str:
    """Format an ExperimentResult as a terminal-safe table."""
    lines = [
        f"{'=' * 60}",
        f"Policy: {result.policy} | Regime: {result.load_regime} | Seeds: {result.n_seeds}",
        f"{'=' * 60}",
        f"{'Metric':<30} {'Mean':>10} {'+/-SD':>10} {'95% CI':>20}",
        f"{'-' * 70}",
    ]
    for key in result.metric_keys:
        mean = result.mean.get(key, 0.0)
        std = result.std.get(key, 0.0)
        lo = result.ci_lower.get(key, 0.0)
        hi = result.ci_upper.get(key, 0.0)
        lines.append(f"{key:<30} {mean:>10.3f} {std:>10.3f} [{lo:>8.3f}, {hi:>8.3f}]")
    return "\n".join(lines)


def format_diagnostics_summary(result: ExperimentResult) -> str:
    """Render compact diagnostics used to verify PCR/bandit activity."""
    d = result.diagnostics_mean
    meta = result.metadata
    return "\n".join(
        [
            "Diagnostics:",
            f"  LOS source: {meta.get('los_backend', 'internal')}",
            f"  PCR activation rate: {100.0 * d.get('pcr_activation_rate', 0.0):.1f}%",
            f"  Avg bandit arm index: {d.get('avg_bandit_weight_idx', -1.0):.2f}",
            f"  Bandit switch rate: {100.0 * d.get('bandit_switch_rate', 0.0):.1f}%",
            f"  Mix adaptive/fixed/pcr-first: {d.get('avg_mix_adaptive', 0.0):.2f}/{d.get('avg_mix_fixed', 0.0):.2f}/{d.get('avg_mix_pcr_first', 0.0):.2f}",
            f"  Avg critical pressure: {d.get('avg_critical_pressure', 0.0):.3f}",
            f"  Avg adaptive PCR bonus: {d.get('avg_adaptive_bonus', 0.0):.3f}",
            f"  Avg assigned PCR patients/tick: {d.get('avg_assigned_pcr_patients', 0.0):.3f}",
            f"  Avg post-shift signal: {d.get('avg_post_shift_signal', 0.0):.3f}",
            f"  Avg late-recovery signal: {d.get('avg_late_recovery_signal', 0.0):.3f}",
        ]
    )
