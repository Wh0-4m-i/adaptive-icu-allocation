"""Trace-driven ablation: full PCR-COCO vs component-removed variants on real MIMIC-IV.

Mirrors the headline trace operating point (full 60,371-stay cohort, per-seed
resampling, Transformer-MoE pred LOS, bed_scale collapse regime, second-shock
family, stress=extreme) and removes one design component at a time to show each
contributes to the overall-CS-4h win. Ablation knobs replicate
`experiment_runner.resolve_experiment_spec` but route through the trace path:

  pcr_coco       full controller (bandit + PCR + COCO + Transformer-MoE LOS)
  no_pcr         theta=1.1, w_pcr=0, reward_backlog_weight=0
  no_coco        zero w3 (COCO) in every bandit arm
  no_bandit      static fixed_weights policy (no online arm selection)
  no_los         constant scoring LOS (strip the Transformer-MoE LOS signal)
  no_pcr_no_coco zero w2 (PCR) + w3 (COCO), reward_backlog_weight=0

Reports each variant's overall CS-4h vs the full controller (gap + Cohen's d):
a real ablation should show the FULL model on top and each removal degrading it.
"""
from __future__ import annotations
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcr_coco_icu.simulator import (
    run_simulation, resolve_load_schedule, resolve_load_schedule_family,
    STRESS_PRESETS,
)
from pcr_coco_icu.config import BanditConfig, PCRThresholds
from scripts.run_trace_experiment import load_canonical_cohort, ci95, cohen_d, METRICS, LOWER_BETTER

VARIANTS = ["pcr_coco", "no_pcr", "no_coco", "no_bandit", "no_los", "no_pcr_no_coco"]


def resolve_variant(name):
    """Return run_simulation kwarg overrides for an ablation variant (trace path).

    Replicates experiment_runner.resolve_experiment_spec, but every variant keeps
    trace_use_pred_los=True (Transformer-MoE scoring LOS) except no_los, which
    swaps in a constant scoring LOS via trace_no_los.
    """
    kw = {"policy": None, "trace_use_pred_los": True}
    if name == "pcr_coco":
        return kw
    if name == "no_bandit":
        # No online arm selection: the static grid-search weights baseline.
        kw["policy"] = "fixed_weights"
        return kw
    if name == "no_los":
        kw["trace_no_los"] = True
        return kw
    if name == "no_pcr":
        thr = PCRThresholds(); thr.theta = 1.1; thr.w_pcr = 0.0
        bc = BanditConfig(); bc.reward_backlog_weight = 0.0
        kw["thresholds"] = thr; kw["bandit_cfg"] = bc
        return kw
    if name == "no_coco":
        bc = BanditConfig()
        bc.weight_library = [(w1, w2, 0.0, w4) for w1, w2, _, w4 in bc.weight_library]
        kw["bandit_cfg"] = bc
        return kw
    if name == "no_pcr_no_coco":
        thr = PCRThresholds(); thr.theta = 1.1; thr.w_pcr = 0.0
        bc = BanditConfig()
        bc.weight_library = [(w1, 0.0, 0.0, w4) for w1, _, _, w4 in bc.weight_library]
        bc.reward_backlog_weight = 0.0
        kw["thresholds"] = thr; kw["bandit_cfg"] = bc
        return kw
    raise ValueError(f"unknown variant: {name}")


_W: dict = {}


def _init_worker(cohort, bed_scale, hours, stress_preset, resample):
    _W["cohort"] = cohort
    _W["bed_scale"] = bed_scale
    _W["hours"] = hours
    _W["resample"] = resample
    _W["stress"] = STRESS_PRESETS[stress_preset] if stress_preset else None


def _run_task(task):
    variant, seed, sched = task
    kw = resolve_variant(variant)
    r = run_simulation(
        hours=_W["hours"], seed=seed, load_schedule=sched, stress=_W["stress"],
        collect_timeseries=True,
        trace_cohort=_W["cohort"], trace_bed_scale=_W["bed_scale"],
        trace_resample=_W["resample"], **kw,
    )
    return variant, {m: float(r.get(m, 0.0)) for m in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="second_shock_family")
    ap.add_argument("--schedule", default=None)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--hours", type=int, default=336)
    ap.add_argument("--max-stays", type=int, default=100000)
    ap.add_argument("--stress", default="extreme")
    ap.add_argument("--bed-scale", type=float, default=0.5)
    ap.add_argument("--resample", action="store_true", default=True)
    ap.add_argument("--no-resample", dest="resample", action="store_false")
    a = ap.parse_args()

    if a.family:
        members = list(resolve_load_schedule_family(a.family))
        scheds = [(m, resolve_load_schedule(m)) for m in members]
        load_desc = f"family={a.family} ({len(scheds)} schedules)"
    else:
        scheds = [(a.schedule, resolve_load_schedule(a.schedule) if a.schedule else None)]
        load_desc = f"schedule={a.schedule or '(none)'}"

    tc = load_canonical_cohort(a.max_stays, use_pred_los=True)
    print(f"\n{'#'*92}")
    print(f"TRACE ABLATION (real MIMIC-IV n={tc.source_n}, scoring_los=pred(MoE), "
          f"resample={'per-seed' if a.resample else 'off'})")
    print(f"{load_desc}  stress={a.stress}  bed_scale={a.bed_scale}  seeds={a.seeds}\n{'#'*92}")

    agg = {v: {m: [] for m in METRICS} for v in VARIANTS}
    tasks = [(v, 1000 + s, sched) for s in range(a.seeds)
             for _, sched in scheds for v in VARIANTS]
    n_workers = min(24, len(tasks))
    print(f"running {len(tasks)} sims on {n_workers} workers...")
    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_worker,
        initargs=(tc, a.bed_scale, a.hours, a.stress, a.resample),
    ) as ex:
        for v, vals in ex.map(_run_task, tasks, chunksize=2):
            for m in METRICS:
                agg[v][m].append(vals[m])

    full = "pcr_coco"
    # Headline first, then the rest of the CS-4h family + secondary metrics.
    order = ["critical_served_within_4h_rate", "recovery_cs_4h_rate",
             "post_shift_cs_4h_rate", "critical_backlog_hours", "deaths_averted_proxy"]
    for m in order:
        full_mean = float(np.mean(agg[full][m]))
        print(f"\n--- {m}  (full pcr_coco = {full_mean:.3f}±{ci95(agg[full][m]):.3f}) ---")
        dirn = "(lower better)" if m in LOWER_BETTER else "(higher better)"
        print(f"{'variant':16} {'mean':>16} {'gap_vs_full_pp':>15} {'contrib_d':>10}  effect {dirn}")
        lower_better = m in LOWER_BETTER
        for v in VARIANTS:
            mean = float(np.mean(agg[v][m]))
            gap = 100.0 * (mean - full_mean)
            d = cohen_d(agg[full][m], agg[v][m])  # full - variant
            # +contrib_d => removing the component DEGRADES this metric (component
            # helps). For higher-better metrics that is d>0 (full beats variant);
            # for lower-better metrics (backlog/wait) it is d<0, so flip the sign.
            contrib_d = -d if lower_better else d
            if v == full:
                tag = "(reference)"
            else:
                tag = ("contributes-STRONG" if contrib_d >= 0.8 else
                       "contributes" if contrib_d >= 0.2 else
                       "negligible" if contrib_d > -0.2 else "removal-HELPS")
            print(f"{v:16} {mean:10.3f}±{ci95(agg[v][m]):5.3f} {gap:+15.1f} {contrib_d:+10.2f}  {tag}")
    print("\nexpected: full pcr_coco on top for overall CS-4h; each removal -> +d (degrades)")


if __name__ == "__main__":
    main()
