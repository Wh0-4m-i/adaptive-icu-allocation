"""tab:timeliness + phase-wait residual-A probe: CS-2h/CS-4h overall + phase CS-4h
(peak/post-shift/recovery) rates and critical wait times, PCR-COCO vs PCR-First-COCO.
Run under PCR_RESIDUAL_LOS=1 OPTION=A. Bed 0.50, 30 seeds x 5 schedules."""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys; sys.path.insert(0, str(REPO))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scripts.run_trace_experiment import load_canonical_cohort, cohen_d, label
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS

POL = [None, "pcr_first_coco"]
RATES = ["critical_served_within_2h_rate", "critical_served_within_4h_rate",
         "peak_cs_4h_rate", "post_shift_cs_4h_rate", "recovery_cs_4h_rate"]
WAITS = ["avg_wait_critical", "peak_avg_wait_critical", "worst_shock_avg_wait_critical"]
M = RATES + WAITS
tc = load_canonical_cohort(100000, use_pred_los=True)
sch = [resolve_load_schedule(m) for m in resolve_load_schedule_family('second_shock_family')]
st = STRESS_PRESETS['extreme']; SEEDS = 30

def task(t):
    p, seed, s = t
    r = run_simulation(hours=336, seed=seed, policy=p, load_schedule=s, stress=st,
                       collect_timeseries=True, trace_cohort=tc, trace_bed_scale=0.50,
                       trace_resample=True, trace_use_pred_los=True)
    return label(p), {m: float(r.get(m, 0.0)) for m in M}

tasks = [(p, 1000+s, x) for s in range(SEEDS) for x in sch for p in POL]
agg = {label(p): {m: [] for m in M} for p in POL}
with ProcessPoolExecutor(max_workers=24) as ex:
    for lab, v in ex.map(task, tasks, chunksize=2):
        for m in M: agg[lab][m].append(v[m])

pc, pf = 'pcr_coco', 'pcr_first_coco'
print("\n=== TIMELINESS (residual-A, bed0.5, 30s) — rates as %, d vs PCR-First ===")
for m in RATES:
    a, b = np.array(agg[pc][m]), np.array(agg[pf][m])
    print(f"  {m:34s} pcr={a.mean()*100:6.2f}  pcr_first={b.mean()*100:6.2f}  d={cohen_d(a,b):+.2f}")
print("--- wait times (h, lower better; d>0 means PCR-COCO shorter) ---")
for m in WAITS:
    a, b = np.array(agg[pc][m]), np.array(agg[pf][m])
    print(f"  {m:34s} pcr={a.mean():6.2f}  pcr_first={b.mean():6.2f}  d={-cohen_d(a,b):+.2f}")
