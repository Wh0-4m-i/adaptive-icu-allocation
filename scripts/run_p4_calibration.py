from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys, os
sys.path.insert(0,str(REPO))
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scripts.run_trace_experiment import load_canonical_cohort
tc=load_canonical_cohort(200000, use_pred_los=True)
acu={'critical':1.0,'serious':0.66,'stable':0.33}
X=[]; y=[]
for p in tc.patients:
    sev=float(p.severity_score); age=float(p.features.get('age',65.0)); g=float(p.features.get('gender_numeric',0.5))
    a=acu.get(p.acuity_tier.value,0.33); d=float(p.features.get('_trace_died',0.0))
    if np.isnan(age): age=65.0
    X.append([sev,age,g,a]); y.append(d)
X=np.array(X); y=np.array(y)
print(f"n={len(y)} mortality_rate={y.mean()*100:.1f}%")
oof=np.zeros(len(y)); skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
for tr,te in skf.split(X,y):
    sc=StandardScaler().fit(X[tr]); lr=LogisticRegression(max_iter=1000,).fit(sc.transform(X[tr]),y[tr])
    oof[te]=lr.predict_proba(sc.transform(X[te]))[:,1]
auroc=roc_auc_score(y,oof); auprc=average_precision_score(y,oof); brier=brier_score_loss(y,oof)
print(f"AUROC={auroc:.3f}  AUPRC={auprc:.3f}  Brier={brier:.3f}  (baseline AUPRC=prevalence={y.mean():.3f})")
# calibration curve (10 bins)
bins=np.linspace(0,1,11); idx=np.digitize(oof,bins)-1; idx=np.clip(idx,0,9)
pred_m=[]; obs_m=[]; 
for b in range(10):
    m=idx==b
    if m.sum()>20: pred_m.append(oof[m].mean()); obs_m.append(y[m].mean())
fig,ax=plt.subplots(figsize=(3.4,3.2))
ax.plot([0,1],[0,1],'--',color='gray',lw=1,label='Perfect')
ax.plot(pred_m,obs_m,'o-',color='#c1272d',lw=1.5,ms=5,label=f'Mortality proxy')
ax.set_xlabel('Predicted mortality'); ax.set_ylabel('Observed mortality'); ax.set_title(f'Calibration (AUROC={auroc:.2f}, Brier={brier:.2f})',fontsize=9)
ax.legend(fontsize=8); ax.grid(alpha=.25); ax.set_xlim(0,1); ax.set_ylim(0,1)
fig.tight_layout(); (RESULTS/'figures').mkdir(parents=True,exist_ok=True); fig.savefig(RESULTS/'figures'/'trace_calibration.png',dpi=200); print('saved calibration plot')
