"""Statistical validation of the locked main result (bed 0.50, crit-exempt default).
  1) paired permutation test: PCR-COCO CS-4h vs pcr_first_coco / best baseline (one-sided)
  2) TOST equivalence: PCR-COCO throughput vs best baseline (margin = 5% of baseline)
  3) bootstrap 95% CI: LOS throughput contribution (pred vs no_los)
Pairs observations by (seed, schedule). crit-exempt is the code default."""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS
from scripts.run_trace_experiment import load_canonical_cohort, label

import os
BED=float(os.environ.get("VAL_BED","0.50")); SEEDS=int(os.environ.get("VAL_SEEDS","16"))
CSK="critical_served_within_4h_rate"; THK="avg_patients_per_hour"
POLICIES=[None,"acuity_fcfs","spt","utility_only","fixed_weights","pcr_first_coco","mbph"]
tc=load_canonical_cohort(100000,use_pred_los=True)
scheds=[(m,resolve_load_schedule(m)) for m in resolve_load_schedule_family('second_shock_family')]
stress=STRESS_PRESETS['extreme']
# units: policy variants + a no_los variant of pcr_coco (key "pcr_coco@nolos")
UNITS={label(p):dict(policy=p,trace_use_pred_los=True) for p in POLICIES}
UNITS["pcr_coco@nolos"]=dict(policy=None,trace_use_pred_los=True,trace_no_los=True)
def task(t):
    u,seed,sn,sc=t; kw=UNITS[u]
    r=run_simulation(hours=336,seed=seed,load_schedule=sc,stress=stress,collect_timeseries=True,
        trace_cohort=tc,trace_bed_scale=BED,trace_resample=True,**kw)
    return u,(seed,sn),float(r.get(CSK,0.0)),float(r.get(THK,0.0))
tasks=[(u,1000+s,sn,sc) for s in range(SEEDS) for sn,sc in scheds for u in UNITS]
cs={u:{} for u in UNITS}; th={u:{} for u in UNITS}
with ProcessPoolExecutor(max_workers=24) as ex:
    for u,key,c,t in ex.map(task,tasks,chunksize=2):
        cs[u][key]=c; th[u][key]=t
keys=sorted(set(cs[label(None)]))
def arr(d,u): return np.array([d[u][k] for k in keys])

def paired_perm(a,b,nperm=20000,seed=0):
    """one-sided: H1 mean(a-b)>0. sign-flip permutation on paired diffs."""
    diff=a-b; obs=diff.mean(); rng=np.random.default_rng(seed); n=len(diff); cnt=0
    for _ in range(nperm):
        s=rng.choice([-1,1],size=n); 
        if (s*diff).mean()>=obs: cnt+=1
    return obs,(cnt+1)/(nperm+1)

def cohen_d_paired(a,b):
    d=a-b; return d.mean()/d.std(ddof=1) if d.std(ddof=1)>0 else 0.0

def tost(a,b,margin,alpha=0.05):
    """equivalence of mean(a) vs mean(b) within +-margin. Returns (equiv, ci90)."""
    from scipy import stats
    d=a-b; n=len(d); m=d.mean(); se=d.std(ddof=1)/np.sqrt(n)
    t1=(m+margin)/se; t2=(m-margin)/se; df=n-1
    p_lower=stats.t.sf(t1,df)        # H0: diff<=-margin
    p_upper=stats.t.cdf(t2,df)       # H0: diff>=+margin
    equiv=(p_lower<alpha) and (p_upper<alpha)
    tcrit=stats.t.ppf(1-alpha,df)
    ci=(m-tcrit*se,m+tcrit*se)       # 90% CI
    return equiv,max(p_lower,p_upper),m,ci

def boot_ci(a,b,nboot=20000,seed=0):
    d=a-b; rng=np.random.default_rng(seed); n=len(d)
    means=[d[rng.integers(0,n,n)].mean() for _ in range(nboot)]
    return d.mean(), np.percentile(means,[2.5,97.5])

pc="pcr_coco"; pcrf="pcr_first_coco"
print(f"\n{'='*78}\nVALIDATION (bed={BED}, {SEEDS} seeds x {len(scheds)} sched = {len(keys)} paired obs, crit-exempt)\n{'='*78}")
# best baseline per metric (by mean)
bases=[label(p) for p in POLICIES if p is not None]
best_cs=max(bases,key=lambda b:arr(cs,b).mean())
print(f"\n[1] PAIRED PERMUTATION — CS-4h win (one-sided, H1: PCR-COCO > baseline)")
for b in [pcrf,best_cs]:
    obs,p=paired_perm(arr(cs,pc),arr(cs,b)); d=cohen_d_paired(arr(cs,pc),arr(cs,b))
    print(f"  PCR-COCO vs {b:16s}: Δ={obs:+.4f}  paired-d={d:+.2f}  p={p:.5f}  {'SIG' if p<0.05 else 'ns'}")
print(f"\n[2] TOST EQUIVALENCE — throughput (margin=5% of baseline mean)")
for b in [pcrf, max(bases,key=lambda x:arr(th,x).mean())]:
    margin=0.05*arr(th,b).mean()
    eq,p,m,ci=tost(arr(th,pc),arr(th,b),margin)
    print(f"  PCR-COCO vs {b:16s}: Δ={m:+.4f}/hr  90%CI=[{ci[0]:+.3f},{ci[1]:+.3f}]  margin=±{margin:.3f}  p={p:.4f}  {'EQUIVALENT' if eq else 'NOT-equiv'}")
print(f"\n[3] BOOTSTRAP 95% CI — LOS throughput contribution (PCR-COCO pred vs no_los)")
m,ci=boot_ci(arr(th,pc),arr(th,"pcr_coco@nolos")); d=cohen_d_paired(arr(th,pc),arr(th,"pcr_coco@nolos"))
print(f"  Δthroughput = {m:+.4f}/hr  95%CI=[{ci[0]:+.4f},{ci[1]:+.4f}]  paired-d={d:+.2f}  {'>0 (LOS contributes)' if ci[0]>0 else 'CI includes 0'}")
obs,p=paired_perm(arr(th,pc),arr(th,"pcr_coco@nolos"))
print(f"  permutation p (pred>no_los) = {p:.5f}  {'SIG' if p<0.05 else 'ns'}")
