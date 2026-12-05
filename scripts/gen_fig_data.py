"""Collect N=30 data for publication figures: frontier (7 policies @ bed 0.50) +
LOS ceiling (no_los/pred/oracle @ beds 0.40/0.50/0.60). Dumps JSON."""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS
from scripts.run_trace_experiment import load_canonical_cohort, ci95, cohen_d, label
SEEDS=30
tc=load_canonical_cohort(100000,use_pred_los=True)
scheds=[resolve_load_schedule(m) for m in resolve_load_schedule_family('second_shock_family')]
stress=STRESS_PRESETS['extreme']
CSK="critical_served_within_4h_rate"; THK="avg_patients_per_hour"

# ---- frontier: 7 policies at bed 0.50 ----
POL=[None,"acuity_fcfs","spt","utility_only","fixed_weights","pcr_first_coco","mbph"]
def ftask(t):
    p,seed,sc=t
    r=run_simulation(hours=336,seed=seed,policy=p,load_schedule=sc,stress=stress,collect_timeseries=True,
        trace_cohort=tc,trace_bed_scale=0.50,trace_resample=True,trace_use_pred_los=True)
    return label(p),float(r.get(THK,0)),float(r.get(CSK,0))
ftasks=[(p,1000+s,sc) for s in range(SEEDS) for sc in scheds for p in POL]
fa={label(p):{'tp':[],'cs':[]} for p in POL}
with ProcessPoolExecutor(max_workers=24) as ex:
    for lab,tp,cs in ex.map(ftask,ftasks,chunksize=2):
        fa[lab]['tp'].append(tp); fa[lab]['cs'].append(cs)
frontier={lab:{'tp':float(np.mean(v['tp'])),'tp_ci':ci95(v['tp']),
               'cs':100*float(np.mean(v['cs'])),'cs_ci':100*ci95(v['cs'])} for lab,v in fa.items()}

# ---- LOS ceiling across beds ----
VAR={"no_los":dict(trace_use_pred_los=True,trace_no_los=True),
     "pred":dict(trace_use_pred_los=True),
     "oracle":dict(trace_use_pred_los=False)}
beds=[0.40,0.50,0.60]
def ctask(t):
    v,bed,seed,sc=t
    r=run_simulation(hours=336,seed=seed,load_schedule=sc,stress=stress,collect_timeseries=True,
        trace_cohort=tc,trace_bed_scale=bed,trace_resample=True,policy=None,**VAR[v])
    return v,bed,float(r.get(THK,0))
ctasks=[(v,b,1000+s,sc) for b in beds for s in range(SEEDS) for sc in scheds for v in VAR]
ca={(v,b):[] for v in VAR for b in beds}
with ProcessPoolExecutor(max_workers=24) as ex:
    for v,b,tp in ex.map(ctask,ctasks,chunksize=2):
        ca[(v,b)].append(tp)
ceiling={}
for b in beds:
    nl=ca[('no_los',b)]; pr=ca[('pred',b)]; orc=ca[('oracle',b)]
    ceiling[b]={'no_los':float(np.mean(nl)),'pred':float(np.mean(pr)),'oracle':float(np.mean(orc)),
                'd_pred':cohen_d(pr,nl),'d_oracle':cohen_d(orc,nl),
                'pred_ci':ci95(pr),'oracle_ci':ci95(orc),'no_los_ci':ci95(nl)}
json.dump({'frontier':frontier,'ceiling':ceiling},open(str(RESULTS / 'trace' / 'fig_data.json'),'w'),indent=2)
print("DONE_FIGDATA"); print(json.dumps({'frontier':frontier,'ceiling':ceiling},indent=2))
