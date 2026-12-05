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
    v,s,si=a
    for k in ('PCR_NO_PEAK_SLA','PCR_BANDIT_NO_REGIME','PCR_NO_ADAPTIVE_CTX'): os.environ.pop(k,None)
    pol=None
    if v=='no_regime': os.environ['PCR_BANDIT_NO_REGIME']='1'
    elif v=='no_sla': os.environ['PCR_NO_PEAK_SLA']='1'
    elif v=='no_badapt': os.environ['PCR_NO_ADAPTIVE_CTX']='1'
    elif v=='no_all': os.environ.update(PCR_NO_PEAK_SLA='1',PCR_BANDIT_NO_REGIME='1',PCR_NO_ADAPTIVE_CTX='1')
    elif v=='fixed': pol='fixed_weights'
    elif v=='pcr_first': pol='pcr_first_coco'
    r=run_simulation(hours=336,seed=1000+s,policy=pol,load_schedule=_SCHEDS[si],stress=_ST,collect_timeseries=True,trace_cohort=_TC,trace_bed_scale=BED,trace_resample=True,trace_use_pred_los=True)
    return v,float(r['critical_served_within_4h_rate']),float(r['critical_served_within_2h_rate']),float(r['avg_patients_per_hour']),float(r['critical_backlog_hours'])
VS=['full','no_regime','no_sla','no_badapt','no_all','fixed','pcr_first']
tasks=[(v,s,si) for v in VS for s in range(SEEDS) for si in range(len(_SCHEDS))]
agg=defaultdict(lambda: defaultdict(list))
with ProcessPoolExecutor(max_workers=22) as ex:
    for v,c4,c2,tp,bl in ex.map(task,tasks,chunksize=4):
        agg[v]['c4'].append(c4);agg[v]['c2'].append(c2);agg[v]['tp'].append(tp);agg[v]['bl'].append(bl)
NM={'full':'Full PCR-COCO','no_regime':'w/o regime-conditioning','no_sla':'w/o peak-SLA guard','no_badapt':'w/o adaptive-context','no_all':'w/o all three (adaptive)','fixed':'Static fixed-weights','pcr_first':'Static PCR-First-COCO'}
print(f"\n{'variant':26} {'CS-4h':>6} {'CS-2h':>6} {'thrpt':>6} {'backlog':>8} {'d_CS4h_vs_full':>14}")
for v in VS:
    d=cohen_d(agg[v]['c4'],agg['full']['c4'])
    print(f"{NM[v]:26} {np.mean(agg[v]['c4'])*100:6.2f} {np.mean(agg[v]['c2'])*100:6.2f} {np.mean(agg[v]['tp']):6.3f} {np.mean(agg[v]['bl']):8.1f} {d:+14.2f}",flush=True)
