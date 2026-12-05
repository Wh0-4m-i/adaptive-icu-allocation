"""LOS-accuracy ceiling: throughput/CS-4h contribution of LOS under pred vs oracle vs none.
full_pred = MoE pred LOS scoring; full_oracle = real LOS scoring; no_los = constant.
If oracle >> pred on throughput contribution, better LOS prediction => more allocation value."""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS
from scripts.run_trace_experiment import load_canonical_cohort, ci95, cohen_d
M=["critical_served_within_4h_rate","avg_patients_per_hour","total_patients_served","served_criticals"]
SEEDS=int(os.environ.get("LC_SEEDS","10")); BED=float(os.environ.get("LC_BED","0.5"))
tc=load_canonical_cohort(100000,use_pred_los=True)
scheds=[resolve_load_schedule(m) for m in resolve_load_schedule_family('second_shock_family')]
stress=STRESS_PRESETS['extreme']
# variant -> run_simulation kwargs
VAR={"no_los":dict(trace_use_pred_los=True,trace_no_los=True),
     "pred":  dict(trace_use_pred_los=True),
     "oracle":dict(trace_use_pred_los=False)}  # real LOS drives scoring
def task(t):
    v,seed,sc=t
    r=run_simulation(hours=336,seed=seed,policy=None,load_schedule=sc,stress=stress,collect_timeseries=True,
        trace_cohort=tc,trace_bed_scale=BED,trace_resample=True,**VAR[v])
    return v,{m:float(r.get(m,0.0)) for m in M}
tasks=[(v,1000+s,sc) for s in range(SEEDS) for sc in scheds for v in VAR]
agg={v:{m:[] for m in M} for v in VAR}
with ProcessPoolExecutor(max_workers=24) as ex:
    for v,vals in ex.map(task,tasks,chunksize=2):
        for m in M: agg[v][m].append(vals[m])
print(f"\n=== LOS CEILING bed={BED} seeds={SEEDS} crit_exempt={os.environ.get('PCR_COCO_EXEMPT_CRITICAL','0')} ===")
for m in M:
    nl=np.mean(agg["no_los"][m]); pr=np.mean(agg["pred"][m]); orc=np.mean(agg["oracle"][m])
    dpr=cohen_d(agg["pred"][m],agg["no_los"][m]); dorc=cohen_d(agg["oracle"][m],agg["no_los"][m])
    print(f"\n  {m}")
    print(f"    no_los={nl:8.3f}  pred={pr:8.3f} (d_vs_nolos={dpr:+.2f})  oracle={orc:8.3f} (d_vs_nolos={dorc:+.2f})")
    print(f"    => LOS-accuracy ceiling: pred captures {100*dpr/dorc if abs(dorc)>0.05 else float('nan'):.0f}% of oracle's contribution")
