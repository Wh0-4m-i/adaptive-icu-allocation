"""Two-objective frontier: throughput vs critical timeliness on real MIMIC-IV.

Tests the reframed selling angle: PCR-COCO (with acuity-aware COCO, i.e.
PCR_COCO_EXEMPT_CRITICAL=1) sits on the Pareto frontier of
  x = throughput        (avg_patients_per_hour / total_patients_served)
  y = critical timeliness (critical_served_within_4h_rate)
where pure-throughput baselines (SPT) win x but lose y, pure-acuity baselines
(acuity_fcfs) win y but lose x, and congestion-aware baselines are dominated.

Run with: PCR_COCO_EXEMPT_CRITICAL=1 OMP_NUM_THREADS=1 ... python scripts/run_trace_frontier.py
Outputs a table, the Pareto set, and a scatter PNG.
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
from scripts.run_trace_experiment import load_canonical_cohort, ci95, label

POLICIES = [None, "acuity_fcfs", "spt", "utility_only", "fixed_weights",
            "pcr_first_coco", "mbph"]
# x = throughput, y = critical timeliness, plus context metrics.
FMETRICS = ["avg_patients_per_hour", "total_patients_served",
            "critical_served_within_4h_rate", "served_criticals",
            "avg_wait_critical", "critical_backlog_hours"]

_W: dict = {}


def _init_worker(cohort, bed_scale, hours, stress_preset, resample):
    _W.update(cohort=cohort, bed_scale=bed_scale, hours=hours, resample=resample,
              stress=STRESS_PRESETS[stress_preset] if stress_preset else None)


def _run_task(task):
    policy, seed, sched = task
    r = run_simulation(
        hours=_W["hours"], seed=seed, policy=policy, load_schedule=sched,
        stress=_W["stress"], collect_timeseries=True,
        trace_cohort=_W["cohort"], trace_bed_scale=_W["bed_scale"],
        trace_resample=_W["resample"], trace_use_pred_los=True,
    )
    return label(policy), {m: float(r.get(m, 0.0)) for m in FMETRICS}


def pareto_front(points):
    """Return labels on the Pareto frontier maximising BOTH x and y."""
    front = []
    for lab, x, y in points:
        dominated = any((x2 >= x and y2 >= y and (x2 > x or y2 > y))
                        for l2, x2, y2 in points if l2 != lab)
        if not dominated:
            front.append(lab)
    return front


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="second_shock_family")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--hours", type=int, default=336)
    ap.add_argument("--max-stays", type=int, default=100000)
    ap.add_argument("--stress", default="extreme")
    ap.add_argument("--bed-scale", type=float, default=0.5)
    ap.add_argument("--resample", action="store_true", default=True)
    ap.add_argument("--png", default=str(RESULTS / "trace/frontier_bed05.png"))
    a = ap.parse_args()

    scheds = [(m, resolve_load_schedule(m)) for m in resolve_load_schedule_family(a.family)]
    tc = load_canonical_cohort(a.max_stays, use_pred_los=True)
    exempt = os.environ.get("PCR_COCO_EXEMPT_CRITICAL", "0") == "1"
    print(f"\n{'#'*88}")
    print(f"2-OBJ FRONTIER (real MIMIC-IV n={tc.source_n}, bed_scale={a.bed_scale}, "
          f"pred LOS, resample, crit_COCO_exempt={'ON' if exempt else 'OFF'})")
    print(f"family={a.family} ({len(scheds)} sched)  stress={a.stress}  seeds={a.seeds}\n{'#'*88}")

    agg = {label(p): {m: [] for m in FMETRICS} for p in POLICIES}
    tasks = [(p, 1000 + s, sc) for s in range(a.seeds) for _, sc in scheds for p in POLICIES]
    with ProcessPoolExecutor(max_workers=min(24, len(tasks)), initializer=_init_worker,
                             initargs=(tc, a.bed_scale, a.hours, a.stress, a.resample)) as ex:
        for lab, vals in ex.map(_run_task, tasks, chunksize=2):
            for m in FMETRICS:
                agg[lab][m].append(vals[m])

    xkey, ykey = "avg_patients_per_hour", "critical_served_within_4h_rate"
    rows = []
    for p in POLICIES:
        lab = label(p)
        rows.append((lab,
                     float(np.mean(agg[lab][xkey])), float(ci95(agg[lab][xkey])),
                     float(np.mean(agg[lab][ykey])), float(ci95(agg[lab][ykey])),
                     float(np.mean(agg[lab]["served_criticals"])),
                     float(np.mean(agg[lab]["avg_wait_critical"]))))
    front = pareto_front([(r[0], r[1], r[3]) for r in rows])

    print(f"\n{'policy':16}{'throughput/hr':>16}{'CS-4h':>14}{'served_crit':>13}"
          f"{'wait_crit':>11}  pareto")
    for lab, xm, xc, ym, yc, sc, wc in sorted(rows, key=lambda r: -r[3]):
        star = "  <== FRONTIER" if lab in front else ""
        tag = "**PCR-COCO**" if lab == "pcr_coco" else lab
        print(f"{tag:16}{xm:9.3f}±{xc:5.3f}{ym:9.3f}±{yc:5.3f}{sc:13.1f}{wc:11.1f}{star}")
    print(f"\nPareto frontier (max throughput & CS-4h): {front}")
    print("SELL HOLDS IF: pcr_coco on frontier; spt high-x/low-y; acuity_fcfs low-x/high-y; "
          "pcr_first_coco/fixed_weights dominated.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for lab, xm, xc, ym, yc, sc, wc in rows:
            is_pc = lab == "pcr_coco"
            ax.errorbar(xm, ym, xerr=xc, yerr=yc, fmt="*" if is_pc else "o",
                        ms=16 if is_pc else 8, capsize=3,
                        color="crimson" if is_pc else ("seagreen" if lab in front else "steelblue"),
                        zorder=3 if is_pc else 2)
            ax.annotate(lab, (xm, ym), textcoords="offset points", xytext=(6, 5), fontsize=8)
        fset = sorted([(r[1], r[3]) for r in rows if r[0] in front])
        if len(fset) > 1:
            ax.plot([p[0] for p in fset], [p[1] for p in fset], "--", color="seagreen",
                    alpha=0.6, zorder=1, label="Pareto frontier")
        ax.set_xlabel("Throughput (patients/hour)")
        ax.set_ylabel("Critical served within 4h (rate)")
        ax.set_title(f"Throughput vs critical timeliness (MIMIC-IV, bed={a.bed_scale}, "
                     f"crit-COCO-exempt={'on' if exempt else 'off'})")
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(a.png, dpi=150)
        print(f"\nsaved figure -> {a.png}")
    except Exception as e:
        print(f"(plot skipped: {e})")


if __name__ == "__main__":
    main()
