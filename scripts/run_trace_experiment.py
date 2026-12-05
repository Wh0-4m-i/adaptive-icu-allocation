"""Trace-driven multi-seed experiment: PCR-COCO vs baselines on real MIMIC-IV.

Replays real ICU stays (real severity/LOS/outcome) through run_simulation under
a chosen load schedule, across seeds, and reports mean +/- 95% CI for the
metrics PCR-COCO is designed to move (deaths-averted, post-shock recovery).
"""
from __future__ import annotations
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcr_coco_icu.trace_loader import load_trace_cohort
from pcr_coco_icu.simulator import (
    run_simulation, resolve_load_schedule, resolve_load_schedule_family,
    STRESS_PRESETS,
)
from pcr_coco_icu.config import CalibrationConfig

COH = str(DATA_ROOT / "mimic-iv/Rich/trace_cohort_mimiciv.csv")
RICH = str(DATA_ROOT / "mimic-iv/Rich/(0) df_mimic_iv.csv")
import os as _os
# PCR_TRACE_PRED_LOS: swap in the strict out-of-fold LOS predictions (default = original in-sample file)
PRED_LOS = _os.environ.get("PCR_TRACE_PRED_LOS",
                           str(RESULTS / "trace/transformer_moe_los_mimiciv.csv"))
PROFILE = str(REPO / "calibration" / "calibrated_profile.json")

POLICIES = [None, "acuity_fcfs", "spt", "utility_only", "fixed_weights",
            "pcr_first_coco", "mbph"]
# Headline metrics mirror the original paper's sell: the CS-4h family under
# regime shift is the PRIMARY differentiator (overall + recovery + post-shift +
# peak), backlog/wait are secondary, deaths_averted is the no-penalty tie.
# CS-2h kept as the stationary "ceiling" check.
METRICS = [
    "critical_served_within_4h_rate",   # overall CS-4h  (OLD PRIMARY)
    "recovery_cs_4h_rate",              # recovery-phase CS-4h (OLD: ~doubles)
    "post_shift_cs_4h_rate",
    "peak_cs_4h_rate",
    "critical_backlog_hours",
    "avg_wait_critical",
    "critical_served_within_2h_rate",   # ceiling check (stationary)
    "deaths_averted_proxy",             # no-penalty tie
    "avg_patients_per_hour",            # throughput (no-regret check)
    "served_criticals",                 # critical throughput
]


def label(p):
    return "pcr_coco" if p is None else p


def ci95(a):
    a = np.asarray(a, dtype=float)
    if len(a) < 2:
        return 0.0
    return 1.96 * a.std(ddof=1) / np.sqrt(len(a))


def cohen_d(a, b):
    """Cohen's d for a - b with pooled SD (matches the paper's effect sizes)."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return 0.0
    return float((a.mean() - b.mean()) / sp)


LOWER_BETTER = {"avg_wait_critical", "post_shift_avg_wait_critical", "critical_backlog_hours"}

# --- parallel worker plumbing (cohort/config shared once per process) ---
_W: dict = {}


def _init_worker(mode, cohort, bed_scale, profile, hours, stress_preset, slope_scale, use_pred_los, resample):
    _W["mode"] = mode
    _W["cohort"] = cohort
    _W["bed_scale"] = bed_scale
    _W["hours"] = hours
    _W["slope_scale"] = slope_scale
    _W["use_pred_los"] = use_pred_los
    _W["resample"] = resample
    _W["stress"] = STRESS_PRESETS[stress_preset] if stress_preset else None
    _W["cal"] = CalibrationConfig(enabled=True, profile_json_path=profile) if mode == "sim" else None


def _run_task(task):
    policy, seed, sched = task
    kw = {}
    if _W["mode"] == "trace":
        kw["trace_cohort"] = _W["cohort"]
        kw["trace_bed_scale"] = _W["bed_scale"]
        kw["trace_delay_slope_scale"] = _W["slope_scale"]
        kw["trace_use_pred_los"] = _W["use_pred_los"]
        kw["trace_resample"] = _W["resample"]
    else:
        kw["calibration"] = _W["cal"]
    r = run_simulation(hours=_W["hours"], seed=seed, policy=policy,
                       load_schedule=sched, stress=_W["stress"],
                       collect_timeseries=True, **kw)
    return label(policy), {m: float(r.get(m, 0.0)) for m in METRICS}


def load_canonical_cohort(max_stays=6000, use_pred_los=True):
    """Canonical trace cohort: stays that have a Transformer-MoE LOS prediction
    (the 60,371-stay set), with predicted LOS attached for scoring."""
    if use_pred_los:
        return load_trace_cohort(COH, RICH, max_stays=max_stays,
                                 pred_los_csv=PRED_LOS, require_pred_los=True)
    return load_trace_cohort(COH, RICH, max_stays=max_stays)


def run(schedule_name=None, family=None, n_seeds=12, hours=336, max_stays=6000,
        stress_preset=None, mode="trace", bed_scale=1.0, slope_scale=1.0,
        cohort_override=None, quiet=False, use_pred_los=True, resample=False):
    # Resolve the set of schedules to average over (a family reproduces the
    # original benchmark, which averaged 5 second-shock schedules per seed).
    if family:
        members = list(resolve_load_schedule_family(family))
        scheds = [(m, resolve_load_schedule(m)) for m in members]
        load_desc = f"family={family} ({len(scheds)} schedules)"
    else:
        scheds = [(schedule_name, resolve_load_schedule(schedule_name) if schedule_name else None)]
        load_desc = f"schedule={schedule_name or '(none)'}"

    stress = STRESS_PRESETS[stress_preset] if stress_preset else None
    cohort = None
    if mode == "trace":
        cohort = cohort_override if cohort_override is not None else load_canonical_cohort(max_stays, use_pred_los)
        tag = (f"trace (MIMIC-IV, n={cohort.source_n}, LR-AUC={cohort.mortality_cv_auc:.3f}, "
               f"bed_scale={bed_scale}, slope_scale={slope_scale}, "
               f"scoring_los={'pred(MoE)' if use_pred_los else 'oracle'}, "
               f"resample={'per-seed' if resample else 'off'})")
    else:
        tag = "sim (calibrated, distribution-sampled)"
    if not quiet:
        print(f"\n{'='*82}\nMODE={tag}\n{load_desc}  stress={stress_preset or '-'}  "
              f"seeds={n_seeds}  (={n_seeds*len(scheds)} runs/policy)\n{'='*82}")

    agg = {label(p): {m: [] for m in METRICS} for p in POLICIES}
    tasks = [(p, 1000 + s, sched)
             for s in range(n_seeds) for _, sched in scheds for p in POLICIES]
    profile = PROFILE
    n_workers = min(24, len(tasks))
    if not quiet:
        print(f"running {len(tasks)} sims on {n_workers} workers...")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(mode, cohort, bed_scale, profile, hours, stress_preset, slope_scale, use_pred_los, resample),
    ) as ex:
        for lab, vals in ex.map(_run_task, tasks, chunksize=2):
            for m in METRICS:
                agg[lab][m].append(vals[m])

    baselines = [label(p) for p in POLICIES if p is not None]
    if not quiet:
        print(f"{'metric':30s} {'pcr_coco':>14} {'best_base':>11} {'beats':>9}")
    total_beats = total_cmp = 0
    for m in METRICS:
        means = {label(p): float(np.mean(agg[label(p)][m])) for p in POLICIES}
        pc = means["pcr_coco"]
        higher = m not in LOWER_BETTER
        bvals = {b: means[b] for b in baselines}
        beats = sum(1 for v in bvals.values() if (pc > v if higher else pc < v))
        best_base = (max if higher else min)(bvals.values())
        total_beats += beats; total_cmp += len(bvals)
        flag = "WIN-all" if beats == len(bvals) else ("lose-some" if beats else "LOSE-all")
        pc_ci = ci95(agg["pcr_coco"][m])
        if not quiet:
            print(f"{m:30s} {pc:8.3f}±{pc_ci:5.3f} {best_base:11.3f} {beats:>3}/{len(bvals):<3} {flag}")
    if not quiet:
        print(f"\nTOTAL: pcr_coco beats {total_beats}/{total_cmp} head-to-head comparisons")
    return agg, total_beats, total_cmp


def sweep(slopes, schedule_name=None, family=None, n_seeds=12, hours=336,
          max_stays=6000, stress_preset=None, bed_scale=1.0, use_pred_los=True):
    """Run the deaths-averted sensitivity sweep over delay-slope scales.

    The delay->mortality slope is a counterfactual that observational MIMIC
    cannot identify (boarding delay is confounded by severity-driven triage),
    so rather than fix it we report how PCR-COCO's deaths_averted ranking holds
    across a plausible band of slope scales.
    """
    tc = load_canonical_cohort(max_stays, use_pred_los)
    baselines = [label(p) for p in POLICIES if p is not None]
    print(f"\n{'#'*82}\nDEATHS-AVERTED DELAY-SLOPE SENSITIVITY  (real MIMIC-IV n={tc.source_n}, "
          f"LR-AUC={tc.mortality_cv_auc:.3f})\nslopes={slopes}  family={family or schedule_name}  "
          f"stress={stress_preset}  seeds={n_seeds}\n{'#'*82}")
    print(f"{'slope_x':>8} {'pcr_coco':>16} {'best_base':>11} {'rank':>6} {'beats':>7}  result")
    rows = []
    for s in slopes:
        agg, _, _ = run(schedule_name=schedule_name, family=family, n_seeds=n_seeds,
                        hours=hours, max_stays=max_stays, stress_preset=stress_preset,
                        mode="trace", bed_scale=bed_scale, slope_scale=s,
                        cohort_override=tc, quiet=True, use_pred_los=use_pred_los)
        m = "deaths_averted_proxy"
        means = {label(p): float(np.mean(agg[label(p)][m])) for p in POLICIES}
        pc = means["pcr_coco"]
        bvals = {b: means[b] for b in baselines}
        beats = sum(1 for v in bvals.values() if pc > v)
        best_base = max(bvals.values())
        # rank of pcr_coco among all policies (1 = best)
        rank = 1 + sum(1 for v in means.values() if v > pc)
        flag = "WIN-all" if beats == len(bvals) else ("lose-some" if beats else "LOSE-all")
        pc_ci = ci95(agg["pcr_coco"][m])
        print(f"{s:8.2f} {pc:9.4f}±{pc_ci:5.4f} {best_base:11.4f} {rank:>4}/7 "
              f"{beats:>3}/{len(bvals):<3} {flag}")
        rows.append((s, pc, best_base, rank, beats))
    return rows


# CS-4h phase metrics reported by the operating-point sweep. The original paper
# separated most strongly on the RECOVERY phase, less on overall — so we report
# all three to locate where (if anywhere) PCR-COCO pulls away from the pack.
COLLAPSE_FOCI = [
    ("overall_cs4h",   "critical_served_within_4h_rate"),   # the win (higher better)
    ("throughput/hr",  "avg_patients_per_hour"),            # no-regret: should TIE (equivalence)
    ("served_crit",    "served_criticals"),
    ("recovery_cs4h",  "recovery_cs_4h_rate"),
    ("postshift_cs4h", "post_shift_cs_4h_rate"),
]


def collapse_sweep(bed_scales, schedule_name=None, family=None, n_seeds=12,
                   hours=336, max_stays=6000, stress_preset="extreme",
                   slope_scale=1.0, focus=None, use_pred_los=True, resample=False):
    """Sweep bed_scale to locate the operating point where baselines collapse.

    Lower bed_scale = fewer beds relative to real LOS demand = harder overload.
    The original sim's headline separation appeared only where baseline CS-4h
    collapsed while PCR-COCO held. We sweep bed_scale on the real trace and, for
    each CS-4h phase metric (overall / recovery / post-shift), report the
    separation + Cohen's d vs the strongest congestion-aware static heuristic
    (pcr_first_coco, per the paper).
    """
    tc = load_canonical_cohort(max_stays, use_pred_los)
    baselines = [label(p) for p in POLICIES if p is not None]
    print(f"\n{'#'*92}\nOPERATING-POINT SWEEP (bed_scale) -> baseline collapse  "
          f"(real MIMIC-IV n={tc.source_n}, scoring_los={'pred(MoE)' if use_pred_los else 'oracle'}, "
          f"resample={'per-seed' if resample else 'off'})\n"
          f"family={family or schedule_name}  "
          f"stress={stress_preset}  slope={slope_scale}  seeds={n_seeds}\n{'#'*92}")
    # Run each bed_scale once; reuse the full agg across all phase metrics.
    aggs = {}
    for bs in bed_scales:
        aggs[bs], _, _ = run(schedule_name=schedule_name, family=family, n_seeds=n_seeds,
                             hours=hours, max_stays=max_stays, stress_preset=stress_preset,
                             mode="trace", bed_scale=bs, slope_scale=slope_scale,
                             cohort_override=tc, quiet=True, use_pred_los=use_pred_los,
                             resample=resample)
    for name, metric in COLLAPSE_FOCI:
        print(f"\n--- {name}  ({metric}) ---")
        print(f"{'bed_x':>6} {'pcr_coco':>14} {'pcr_first':>10} {'best_base':>10} "
              f"{'worst_base':>10} {'gap_pp':>7} {'d_vs_pcrf':>10}  sep")
        for bs in bed_scales:
            agg = aggs[bs]
            means = {label(p): float(np.mean(agg[label(p)][metric])) for p in POLICIES}
            pc = means["pcr_coco"]
            pcrf = means.get("pcr_first_coco", float("nan"))
            bvals = {b: means[b] for b in baselines}
            best_base = max(bvals.values()); worst_base = min(bvals.values())
            gap_pp = 100.0 * (pc - best_base)
            d = cohen_d(agg["pcr_coco"][metric], agg["pcr_first_coco"][metric])
            sep = ("STRONG" if d >= 0.8 and gap_pp > 0 else
                   "weak" if d >= 0.2 and gap_pp > 0 else
                   "tie/none")
            pc_ci = ci95(agg["pcr_coco"][metric])
            print(f"{bs:6.2f} {pc:8.3f}±{pc_ci:4.3f} {pcrf:10.3f} {best_base:10.3f} "
                  f"{worst_base:10.3f} {gap_pp:+7.1f} {d:+10.2f}  {sep}")
    print("\nlooking for: baseline CS-4h collapsing while gap_pp>0 and d>=0.8 (STRONG separation)")
    return aggs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", default=None)
    ap.add_argument("--family", default=None)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--hours", type=int, default=336)
    ap.add_argument("--max-stays", type=int, default=6000)
    ap.add_argument("--stress", default=None)
    ap.add_argument("--mode", default="trace", choices=["trace", "sim"])
    ap.add_argument("--bed-scale", type=float, default=1.0)
    ap.add_argument("--slope-scale", type=float, default=1.0,
                    help="single-run delay->mortality slope multiplier")
    ap.add_argument("--slope-sweep", default=None,
                    help="comma list of slope scales, e.g. 0.5,1.0,1.5,2.0 (runs sensitivity sweep)")
    ap.add_argument("--bed-sweep", default=None,
                    help="comma list of bed_scale values, e.g. 1.0,0.85,0.7,0.55 (operating-point/collapse sweep)")
    ap.add_argument("--focus", default="critical_served_within_4h_rate",
                    help="metric for the bed-sweep separation analysis")
    ap.add_argument("--scoring-los", default="pred", choices=["pred", "oracle"],
                    help="controller scoring LOS: pred=Transformer-MoE (deployable), oracle=real LOS")
    ap.add_argument("--resample", action="store_true",
                    help="per-seed shuffle of the trace pool so each seed replays a different "
                         "random subset of the full cohort (covers all stays; CIs include "
                         "patient-sampling variance). Use with a large --max-stays.")
    a = ap.parse_args()
    use_pred = (a.scoring_los == "pred")
    if a.bed_sweep:
        beds = [float(x) for x in a.bed_sweep.split(",")]
        collapse_sweep(beds, schedule_name=a.schedule, family=a.family, n_seeds=a.seeds,
                       hours=a.hours, max_stays=a.max_stays, stress_preset=a.stress,
                       slope_scale=a.slope_scale, focus=a.focus, use_pred_los=use_pred,
                       resample=a.resample)
    elif a.slope_sweep:
        slopes = [float(x) for x in a.slope_sweep.split(",")]
        sweep(slopes, schedule_name=a.schedule, family=a.family, n_seeds=a.seeds,
              hours=a.hours, max_stays=a.max_stays, stress_preset=a.stress,
              bed_scale=a.bed_scale, use_pred_los=use_pred)
    else:
        run(schedule_name=a.schedule, family=a.family, n_seeds=a.seeds, hours=a.hours,
            max_stays=a.max_stays, stress_preset=a.stress, mode=a.mode, bed_scale=a.bed_scale,
            slope_scale=a.slope_scale, use_pred_los=use_pred, resample=a.resample)
