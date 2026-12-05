from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys, os
sys.path.insert(0,str(REPO))
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scripts.run_trace_experiment import load_canonical_cohort, cohen_d
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, STRESS_PRESETS
_TC=load_canonical_cohort(100000, use_pred_los=True)
_ST=STRESS_PRESETS['extreme']; SEEDS=15; BED=0.50
UNSEEN=['triple_wave_timing','prolonged_surge_timing','early_spike_timing']  # not in tuning family
def task(a):
    sched,pol,s=a
    r=run_simulation(hours=336,seed=3000+s,policy=(None if pol=='pcr_coco' else pol),load_schedule=resolve_load_schedule(sched),stress=_ST,collect_timeseries=True,trace_cohort=_TC,trace_bed_scale=BED,trace_resample=True,trace_use_pred_los=True)
    return sched,pol,float(r['critical_served_within_4h_rate']),float(r['avg_patients_per_hour'])
tasks=[(sc,p,s) for sc in UNSEEN for p in ['pcr_coco','pcr_first_coco'] for s in range(SEEDS)]
agg=defaultdict(lambda: defaultdict(list))
with ProcessPoolExecutor(max_workers=20) as ex:
    for sc,p,c4,tp in ex.map(task,tasks,chunksize=3):
        agg[(sc,p)]['c4'].append(c4); agg[(sc,p)]['tp'].append(tp)
print(f"\n{'unseen schedule':24} {'PCR-COCO':>9} {'PCR-First':>10} {'gap_pp':>7} {'d':>6} {'thrpt_d':>8}")
gaps=[]; ds=[]
for sc in UNSEEN:
    pc=agg[(sc,'pcr_coco')]['c4']; pf=agg[(sc,'pcr_first_coco')]['c4']
    gap=(np.mean(pc)-np.mean(pf))*100; d=cohen_d(pc,pf)
    tpd=cohen_d(agg[(sc,'pcr_coco')]['tp'],agg[(sc,'pcr_first_coco')]['tp'])
    gaps.append(gap); ds.append(d)
    print(f"{sc:24} {np.mean(pc)*100:9.2f} {np.mean(pf)*100:10.2f} {gap:+7.2f} {d:+6.2f} {tpd:+8.2f}")
print(f"\nunseen-schedule mean: CS-4h gap {np.mean(gaps):+.1f}pp, d {np.mean(ds):+.2f} (throughput ~equivalent)")
