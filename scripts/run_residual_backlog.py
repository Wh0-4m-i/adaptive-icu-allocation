"""Residual-LOS §8 supplement: cohort N, mean/residual LOS, bed count B@0.50,
and PCR-COCO default critical backlog (30 seeds x 5 schedules).

Reads residual config from env (PCR_RESIDUAL_LOS / _OPTION / _TDEC_H / _FLOOR_H),
so run it once per option. Mirrors the p3 'default' config row for backlog and
the simulator's own Little's-law sizing for the bed count (byte-identical path).
"""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys, os
sys.path.insert(0, str(REPO))
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scripts.run_trace_experiment import load_canonical_cohort, ci95
from pcr_coco_icu.simulator import (run_simulation, resolve_load_schedule,
                                    resolve_load_schedule_family, STRESS_PRESETS,
                                    _trace_resources)
from pcr_coco_icu.trace_loader import residual_los_config

BED = float(os.environ.get("VAL_BED", "0.50"))
SEEDS = int(os.environ.get("VAL_SEEDS", "30"))
_TC = load_canonical_cohort(100000, use_pred_los=True)
_SCHEDS = [resolve_load_schedule(m) for m in resolve_load_schedule_family('second_shock_family')]
_ST = STRESS_PRESETS['extreme']

on, t_dec, option, floor = residual_los_config()
mean_full = _TC.mean_los_hours()
mean_res = _TC.mean_residual_los_hours(t_dec, option, floor) if on else mean_full
# Authoritative bed count via the simulator's own sizing path (same defaults it uses).
beds = len(_trace_resources(_TC, bed_scale=BED, seed=99))

print(f"\n{'='*78}")
print(f"RESIDUAL SUPPLEMENT  residual_on={on} option={option} t_dec={t_dec} floor={floor}  bed_scale={BED}")
print(f"{'='*78}")
print(f"  cohort N               = {len(_TC.patients)}")
print(f"  mean FULL LOS (h)      = {mean_full:.2f}")
print(f"  mean RESIDUAL LOS (h)  = {mean_res:.2f}")
print(f"  bed count B @ beta={BED} = {beds}")

def task(a):
    s, si = a
    r = run_simulation(hours=336, seed=1000+s, policy=None, load_schedule=_SCHEDS[si],
                       stress=_ST, collect_timeseries=True, trace_cohort=_TC,
                       trace_bed_scale=BED, trace_resample=True, trace_use_pred_los=True)
    return (float(r['critical_served_within_4h_rate']),
            float(r['avg_patients_per_hour']),
            float(r['critical_backlog_hours']))

tasks = [(s, si) for s in range(SEEDS) for si in range(len(_SCHEDS))]
agg = defaultdict(list)
with ProcessPoolExecutor(max_workers=22) as ex:
    for c4, tp, bl in ex.map(task, tasks, chunksize=4):
        agg['c4'].append(c4); agg['tp'].append(tp); agg['bl'].append(bl)

n = len(agg['bl'])
print(f"\n  PCR-COCO default ({SEEDS} seeds x {len(_SCHEDS)} sched = {n} obs):")
print(f"    CS-4h            = {np.mean(agg['c4'])*100:6.2f} +/- {ci95(agg['c4'])*100:.2f} %")
print(f"    throughput       = {np.mean(agg['tp']):7.3f} /h")
print(f"    critical backlog = {np.mean(agg['bl']):8.1f} +/- {ci95(agg['bl']):.1f} h", flush=True)
