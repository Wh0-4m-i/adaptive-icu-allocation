from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys, os
sys.path.insert(0,str(REPO))
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scripts.run_trace_experiment import load_canonical_cohort, ci95
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS
_TC=load_canonical_cohort(100000, use_pred_los=True)
_SCHEDS=[resolve_load_schedule(m) for m in resolve_load_schedule_family('second_shock_family')]
_ST=STRESS_PRESETS['extreme']; SEEDS=30; BED=0.50
SWEEP_KEYS=['PCR_W_PCR','PCR_COCO_CRIT_LOS_W','PCR_COCO_NONCRIT_BOOST','PCR_COCO_EXEMPT_CRITICAL']
CONFIGS={
 'default':{}, 'PCR-weight 0.15':{'PCR_W_PCR':'0.15'},'PCR-weight 0.40':{'PCR_W_PCR':'0.40'},'PCR-weight 0.60':{'PCR_W_PCR':'0.60'},
 'COCO/LOS-w 0.25':{'PCR_COCO_CRIT_LOS_W':'0.25'},'COCO/LOS-w 0.75':{'PCR_COCO_CRIT_LOS_W':'0.75'},'COCO/LOS-w 1.0':{'PCR_COCO_CRIT_LOS_W':'1.0'},
 'util(noncrit) 0.7':{'PCR_COCO_NONCRIT_BOOST':'0.7'},'util(noncrit) 1.3':{'PCR_COCO_NONCRIT_BOOST':'1.3'},'util(noncrit) 1.6':{'PCR_COCO_NONCRIT_BOOST':'1.6'},
 'acuity-exempt OFF':{'PCR_COCO_EXEMPT_CRITICAL':'0'},
}
def task(a):
    cfgname,s,si=a
    for k in SWEEP_KEYS: os.environ.pop(k,None)
    for k,v in CONFIGS[cfgname].items(): os.environ[k]=v
    r=run_simulation(hours=336,seed=1000+s,policy=None,load_schedule=_SCHEDS[si],stress=_ST,collect_timeseries=True,trace_cohort=_TC,trace_bed_scale=BED,trace_resample=True,trace_use_pred_los=True)
    return cfgname,float(r['critical_served_within_4h_rate']),float(r['avg_patients_per_hour']),float(r['critical_backlog_hours'])
tasks=[(c,s,si) for c in CONFIGS for s in range(SEEDS) for si in range(len(_SCHEDS))]
agg=defaultdict(lambda: defaultdict(list))
with ProcessPoolExecutor(max_workers=22) as ex:
    for c,c4,tp,bl in ex.map(task,tasks,chunksize=4):
        agg[c]['c4'].append(c4);agg[c]['tp'].append(tp);agg[c]['bl'].append(bl)
print(f"\n{'config':22} {'CS-4h':>8} {'thrpt':>7} {'backlog':>8}")
for c in CONFIGS:
    print(f"{c:22} {np.mean(agg[c]['c4'])*100:6.2f}±{ci95(agg[c]['c4'])*100:.2f} {np.mean(agg[c]['tp']):7.3f} {np.mean(agg[c]['bl']):8.1f}",flush=True)
