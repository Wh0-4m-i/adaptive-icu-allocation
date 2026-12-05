from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys, os
sys.path.insert(0,str(REPO))
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scripts.run_trace_experiment import load_canonical_cohort, cohen_d
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS
_TC=load_canonical_cohort(100000, use_pred_los=True)
_SCHEDS=[resolve_load_schedule(m) for m in resolve_load_schedule_family('second_shock_family')]
_ST=STRESS_PRESETS['extreme']; SEEDS=30; BED=0.50
def task(a):
    pol,s,si=a
    r=run_simulation(hours=336,seed=1000+s,policy=(None if pol=='pcr_coco' else pol),load_schedule=_SCHEDS[si],stress=_ST,collect_timeseries=True,trace_cohort=_TC,trace_bed_scale=BED,trace_resample=True,trace_use_pred_los=True)
    return pol,float(r['critical_served_within_4h_rate']),float(r['critical_served_within_2h_rate']),float(r['avg_patients_per_hour']),float(r['critical_backlog_hours']),float(r['avg_wait_critical'])
POLS=['pcr_coco','dynamic_priority']
tasks=[(p,s,si) for p in POLS for s in range(SEEDS) for si in range(len(_SCHEDS))]
agg=defaultdict(lambda: defaultdict(list))
with ProcessPoolExecutor(max_workers=22) as ex:
    for p,c4,c2,tp,bl,wt in ex.map(task,tasks,chunksize=4):
        for k,v in zip(['c4','c2','tp','bl','wt'],[c4,c2,tp,bl,wt]): agg[p][k].append(v)
print(f"\n{'policy':18} {'CS-4h':>6} {'CS-2h':>6} {'thrpt':>6} {'backlog':>8} {'delay':>6} {'d_vs_pcr':>9}")
for p in POLS:
    d=cohen_d(agg[p]['c4'],agg['pcr_coco']['c4'])
    print(f"{p:18} {np.mean(agg[p]['c4'])*100:6.2f} {np.mean(agg[p]['c2'])*100:6.2f} {np.mean(agg[p]['tp']):6.3f} {np.mean(agg[p]['bl']):8.1f} {np.mean(agg[p]['wt']):6.1f} {d:+9.2f}",flush=True)
