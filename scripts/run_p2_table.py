from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys, os, time
sys.path.insert(0,str(REPO))
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scripts.run_trace_experiment import load_canonical_cohort, cohen_d
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS
_TC=load_canonical_cohort(100000, use_pred_los=True)
_SCHEDS=[resolve_load_schedule(m) for m in resolve_load_schedule_family('second_shock_family')]
_ST=STRESS_PRESETS['extreme']; SEEDS=30; BED=0.50
# name -> (policy, env, trace_no_los)
POL={'PCR-COCO':(None,{},False),'Dynamic-priority':('dynamic_priority',{},False),
     'Bandit w/o regime':(None,{'PCR_BANDIT_NO_REGIME':'1'},False),
     'PCR-COCO w/o LOS':(None,{},True),'PCR-First-COCO':('pcr_first_coco',{},False)}
def sim(name,seed,si):
    pol,env,nolos=POL[name]
    os.environ.pop('PCR_BANDIT_NO_REGIME',None)
    for k,v in env.items(): os.environ[k]=v
    return run_simulation(hours=336,seed=1000+seed,policy=pol,load_schedule=_SCHEDS[si],stress=_ST,collect_timeseries=True,trace_cohort=_TC,trace_bed_scale=BED,trace_resample=True,trace_use_pred_los=True,trace_no_los=nolos)
def task(a):
    name,s,si=a; r=sim(name,s,si)
    return name,float(r['critical_served_within_2h_rate']),float(r['critical_served_within_4h_rate']),float(r['avg_patients_per_hour']),float(r['critical_backlog_hours']),float(r['avg_wait_critical'])
tasks=[(n,s,si) for n in POL for s in range(SEEDS) for si in range(len(_SCHEDS))]
agg=defaultdict(lambda: defaultdict(list))
with ProcessPoolExecutor(max_workers=22) as ex:
    for n,c2,c4,tp,bl,wt in ex.map(task,tasks,chunksize=4):
        for k,v in zip(['c2','c4','tp','bl','wt'],[c2,c4,tp,bl,wt]): agg[n][k].append(v)
# runtime: serial timing, 4 sims/policy
print("timing (serial)...",flush=True)
rt={}
for n in POL:
    ts=[]
    for s in range(4):
        t0=time.perf_counter(); sim(n,s,0); ts.append(time.perf_counter()-t0)
    rt[n]=np.mean(ts)
print(f"\n{'policy':20} {'CS-2h':>6} {'CS-4h':>6} {'thrpt':>6} {'backlog':>8} {'delay':>6} {'runtime(s)':>10}")
for n in POL:
    print(f"{n:20} {np.mean(agg[n]['c2'])*100:6.2f} {np.mean(agg[n]['c4'])*100:6.2f} {np.mean(agg[n]['tp']):6.3f} {np.mean(agg[n]['bl']):8.1f} {np.mean(agg[n]['wt']):6.1f} {rt[n]:10.2f}",flush=True)
