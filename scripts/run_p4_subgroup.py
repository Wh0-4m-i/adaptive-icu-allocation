from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys, os
sys.path.insert(0,str(REPO))
os.environ['PCR_LOG_PATIENT_OUTCOMES']='1'
import numpy as np
import pcr_coco_icu.simulator as S
from scripts.run_trace_experiment import load_canonical_cohort
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS
tc=load_canonical_cohort(200000, use_pred_los=True)
scheds=[resolve_load_schedule(m) for m in resolve_load_schedule_family('second_shock_family')]
st=STRESS_PRESETS['extreme']; SEEDS=10; BED=0.50
S._PATIENT_LOG.clear()
for s in range(SEEDS):
    for sch in scheds:
        run_simulation(hours=336,seed=2000+s,policy=None,load_schedule=sch,stress=st,collect_timeseries=True,trace_cohort=tc,trace_bed_scale=BED,trace_resample=True,trace_use_pred_los=True)
log=S._PATIENT_LOG
import pandas as pd
age=np.array([r[0] for r in log]); gender=np.array([r[1] for r in log]); w4=np.array([r[2] for r in log]); wait=np.array([r[3] for r in log]); acu=np.array([r[4] for r in log])
print(f"logged served patients: {len(log)}")
print(f"\n=== BY ACUITY TIER (served-within-4h + delay) ===")
print(f"{'tier':10} {'n':>7} {'within4h(%)':>11} {'delay(h)':>9}")
for t in ['critical','serious','stable']:
    m=acu==t; 
    if m.sum()>50: print(f"{t:10} {int(m.sum()):>7} {w4[m].mean()*100:11.1f} {wait[m].mean():9.1f}")
print(f"\n=== CRITICAL by SEX / AGE ===")
c=acu=='critical'
print(f"{'subgroup':12} {'n':>7} {'CS-4h(%)':>9} {'wait(h)':>8}")
for gv,lab in [((gender<0.5)&c,'sex=A'),((gender>=0.5)&c,'sex=B')]:
    if gv.sum()>50: print(f"{lab:12} {int(gv.sum()):>7} {w4[gv].mean()*100:9.1f} {wait[gv].mean():8.1f}")
for lo,hi,lab in [(0,50,'age<50'),(50,65,'age 50-65'),(65,80,'age 65-80'),(80,200,'age>=80')]:
    m=(age>=lo)&(age<hi)&c
    if m.sum()>50: print(f"{lab:12} {int(m.sum()):>7} {w4[m].mean()*100:9.1f} {wait[m].mean():8.1f}")

# Care unit and admission type (critical patients). Admission type is joined from the cohort CSV by stay id.
group=np.array([r[6] for r in log]); pid=[r[5] for r in log]
coh=pd.read_csv(str(DATA_ROOT/"mimic-iv/Rich/trace_cohort_mimiciv.csv"),usecols=["icustay_id","admission_type"])
pid2adm=dict(zip("T"+coh["icustay_id"].astype(str),coh["admission_type"]))
adm=np.array([pid2adm.get(p,"") for p in pid])
print(f"\n=== CRITICAL by ICU-TYPE GROUP (first care unit) ===")
print(f"{'group':12} {'n':>7} {'CS-4h(%)':>9} {'wait(h)':>8}")
for g in sorted(set(group[c])):
    m=(group==g)&c
    if m.sum()>50: print(f"{g:12} {int(m.sum()):>7} {w4[m].mean()*100:9.1f} {wait[m].mean():8.1f}")
COARSE={"DIRECT EMER.":"emergency","EW EMER.":"emergency","URGENT":"urgent","ELECTIVE":"elective/observation",
        "OBSERVATION ADMIT":"elective/observation","SURGICAL SAME DAY ADMISSION":"elective/observation",
        "AMBULATORY OBSERVATION":"elective/observation","DIRECT OBSERVATION":"elective/observation","EU OBSERVATION":"elective/observation"}
coarse=np.array([COARSE.get(a,"") for a in adm])
print(f"\n=== CRITICAL by ADMISSION TYPE (coarse) ===")
print(f"{'group':22} {'n':>7} {'CS-4h(%)':>9} {'wait(h)':>8}")
for g in ["emergency","urgent","elective/observation"]:
    m=(coarse==g)&c
    if m.sum()>50: print(f"{g:22} {int(m.sum()):>7} {w4[m].mean()*100:9.1f} {wait[m].mean():8.1f}")
