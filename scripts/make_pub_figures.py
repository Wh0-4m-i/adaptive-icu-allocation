"""Generate all publication figures for the trace-driven allocation results.

Outputs (300 dpi PNG) -> figures/:
  trace_bedsweep.png   CS-4h win + throughput equivalence across bed scale
  trace_frontier.png   throughput-vs-CS-4h Pareto frontier (bed 0.50)
  trace_confound.png   acuity-LOS confound + acuity-aware fix
  trace_losvalue.png   LOS-prediction value (MoE vs oracle) grows with scarcity
  trace_ablation.png   component ablation (CS-4h by variant)
  trace_schedule.png   non-stationary multi-shock load profile

Data sources: results/trace/fig_data.json (frontier + ceiling, N=30),
MAIN_bedsweep_30seed.log / ablation_30seed.log (values inlined below), and the
load-schedule definitions. All numbers are the N=30 figures reported in the paper.
"""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
FIG = ROOT/'figures'/'Details'; FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
 'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':9,
 'axes.linewidth':0.8,'axes.titlesize':8,'axes.labelsize':9,
 'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.5,
 'figure.dpi':300,'savefig.dpi':300,'savefig.bbox':'tight','legend.frameon':False})
C={'pcr':'#c1272d','base':'#2b6cb0','gray':'#6b6b6b','orange':'#e07b39','green':'#2e8540'}
data=json.load(open(RESULTS/'trace'/'fig_data.json'))

# ---- 1. bedsweep (MAIN_bedsweep_30seed.log) ----
bed=np.array([0.40,0.45,0.50,0.55,0.60,0.65])
cs_pcr=np.array([14.8,18.0,19.8,21.2,23.9,28.2]); cs_ci=np.array([0.4,0.4,0.4,0.5,0.6,1.8])
cs_pcrf=np.array([11.9,14.4,16.3,17.9,20.4,24.7]); cs_best=np.array([12.2,14.8,16.7,18.3,20.7,24.8])
tp_pcr=np.array([2.077,2.399,2.607,2.810,3.111,3.308]); tp_ci=np.array([.029,.033,.036,.038,.042,.044])
tp_pcrf=np.array([2.100,2.417,2.623,2.827,3.127,3.323])
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
ax[0].errorbar(bed,cs_pcr,yerr=1.96*cs_ci,marker='o',color=C['pcr'],lw=2,capsize=2.5,label='PCR-COCO')
ax[0].plot(bed,cs_pcrf,marker='s',color=C['base'],lw=1.4,ls='--',ms=5,label='PCR-First-COCO')
ax[0].plot(bed,cs_best,marker='^',color=C['gray'],lw=1.1,ls=':',ms=5,label='Best baseline')
ax[0].set_xlabel('Bed scale (capacity)'); ax[0].set_ylabel('Overall CS-4h (%)')
ax[0].set_title('(a) Critical timeliness'); ax[0].legend(); ax[0].grid(alpha=.25); ax[0].invert_xaxis()
ax[1].errorbar(bed,tp_pcr,yerr=1.96*tp_ci,marker='o',color=C['pcr'],lw=2,capsize=2.5,label='PCR-COCO')
ax[1].plot(bed,tp_pcrf,marker='s',color=C['base'],lw=1.4,ls='--',ms=5,label='PCR-First-COCO')
ax[1].set_xlabel('Bed scale (capacity)'); ax[1].set_ylabel('Throughput (patients/h)')
ax[1].set_title('(b) Throughput (equivalent)'); ax[1].legend(); ax[1].grid(alpha=.25); ax[1].invert_xaxis()
fig.tight_layout(); fig.savefig(FIG/'trace_bedsweep.png'); plt.close(fig)

# ---- 2. frontier (fig_data.json) ----
fr=data['frontier']; pts={k:(v['tp'],v['cs'],v['tp_ci'],v['cs_ci']) for k,v in fr.items()}
front=[k for k in pts if not any((x2>=pts[k][0] and y2>=pts[k][1] and (x2>pts[k][0] or y2>pts[k][1]))
        for k2,(x2,y2,_,_) in pts.items() if k2!=k)]
nm={'pcr_coco':'PCR-COCO','acuity_fcfs':'Acuity-FCFS','spt':'SPT','utility_only':'Utility-Only / MBPH',
    'fixed_weights':'Fixed-Wts','pcr_first_coco':'PCR-First-COCO','dynamic_priority':'Dynamic-priority','mbph':None}
off={'pcr_coco':(8,6),'acuity_fcfs':(-30,12),'spt':(8,-4),'utility_only':(8,-3),'fixed_weights':(-2,13),'pcr_first_coco':(6,-11),'dynamic_priority':(9,-1)}
fig,ax=plt.subplots(figsize=(3.6,3.0))
fp=sorted([(pts[k][0],pts[k][1]) for k in front])
ax.plot([p[0] for p in fp],[p[1] for p in fp],'--',color=C['green'],lw=1,alpha=.6,zorder=1,label='Pareto frontier')
colmap={'pcr_coco':C['pcr'],'acuity_fcfs':C['base'],'fixed_weights':C['base'],
        'dynamic_priority':C['orange'],'pcr_first_coco':C['green'],'spt':C['green'],
        'utility_only':'black','mbph':'black'}
for k,(x,y,xc,yc) in pts.items():
    pc=(k=='pcr_coco'); dp=(k=='dynamic_priority')
    mk='*' if pc else ('D' if dp else 'o')
    col=colmap.get(k,C['base'])
    ax.errorbar(x,y,xerr=xc,yerr=yc,fmt=mk,ms=16 if pc else (7 if dp else 6),capsize=2,
        color=col,ecolor=C['gray'],elinewidth=0.6,zorder=4 if pc else 3)
    if nm[k]: ax.annotate(nm[k],(x,y),textcoords='offset points',xytext=off[k],fontsize=6.6,
        fontweight='bold' if pc else 'normal',color=C['pcr'] if pc else (C['orange'] if dp else 'black'))
ax.set_xlabel('Throughput (patients/h)'); ax.set_ylabel('Overall CS-4h (%)')
ax.set_title('Throughput--timeliness frontier (bed 0.50, $n{=}30$)')
ax.set_xlim(2.545,2.645); ax.set_ylim(15.0,20.6); ax.legend(loc='center left'); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(FIG/'trace_frontier.png'); plt.close(fig)

# ---- 3. confound ----
fig,ax=plt.subplots(1,2,figsize=(7.0,2.9))
ac=['Stable','Serious','Critical']; los=[55.3,73.7,78.5]
ax[0].bar(range(3),los,color=['#9ecae1','#fd8d3c','#de2d26'],edgecolor='black',lw=0.5)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(ac); ax[0].set_ylabel('Mean predicted LOS (h)')
ax[0].set_title('(a) LOS rises with acuity'); ax[0].grid(alpha=.25,axis='y')
for i,v in enumerate(los): ax[0].text(i,v+2,f'{v:.0f} h',ha='center',fontsize=7.5)
grp=['CS-4h (%)','Backlog (10 h)']; before=[18.9,26.5]; after=[19.8,17.0]; xx=np.arange(2); w=0.36
ax[1].bar(xx-w/2,before,w,label='Naive COCO',color=C['gray'],edgecolor='black',lw=0.5)
ax[1].bar(xx+w/2,after,w,label='Acuity-aware',color=C['pcr'],edgecolor='black',lw=0.5)
ax[1].set_xticks(xx); ax[1].set_xticklabels(grp); ax[1].set_title('(b) Acuity-aware fix'); ax[1].legend(); ax[1].grid(alpha=.25,axis='y')
ax[1].annotate('$-36\\%$',xy=(1.0,21),fontsize=8,color=C['pcr'],ha='center')
fig.tight_layout(); fig.savefig(FIG/'trace_confound.png'); plt.close(fig)

# ---- 4. LOS value (fig_data.json ceiling) ----
cl=data['ceiling']; beds=sorted(cl,key=float); bx=[float(b) for b in beds]
dp=[cl[b]['d_pred'] for b in beds]; do=[cl[b]['d_oracle'] for b in beds]
fig,ax=plt.subplots(figsize=(3.6,2.8))
ax.plot(bx,do,'-^',color=C['green'],lw=1.4,ms=6,label='Oracle LOS (perfect)')
ax.plot(bx,dp,'-o',color=C['pcr'],lw=1.7,ms=6,label='Transformer-MoE (predicted)')
ax.axhline(0,color=C['gray'],lw=0.6); ax.axhspan(-0.2,0.2,color=C['gray'],alpha=0.08)
for x,p,o in zip(bx,dp,do): ax.annotate(f'{100*p/o:.0f}%',(x,p),textcoords='offset points',xytext=(0,-12),fontsize=6.5,ha='center',color=C['pcr'])
ax.set_xlabel('Bed scale (capacity)'); ax.set_ylabel("Throughput gain vs. no-LOS (Cohen's $d$)")
ax.set_title('LOS prediction value grows with scarcity')
ax.invert_xaxis(); ax.legend(loc='upper right'); ax.grid(alpha=.25)
ax.text(0.50,-0.13,'%: fraction of oracle gain captured by MoE',fontsize=6,color=C['gray'],ha='center')
fig.tight_layout(); fig.savefig(FIG/'trace_losvalue.png'); plt.close(fig)

# ---- 5. ablation (ablation_30seed.log) ----
variants=['Full','w/o\nBandit','w/o\nPCR','w/o\nCOCO','w/o PCR\n+COCO','w/o\nLOS']
cs=[19.8,16.7,19.7,19.8,19.3,19.6]; dd=[None,'+1.19','+0.04','+0.01','+0.19','+0.10']
fig,ax=plt.subplots(figsize=(5.4,2.9))
cols=[C['pcr']]+[C['orange'] if v.startswith('w/o\nBandit') else C['base'] for v in variants[1:]]
ax.bar(range(6),cs,color=cols,width=0.68,edgecolor='black',lw=0.5)
ax.axhline(19.8,ls='--',lw=0.8,color=C['gray'],zorder=0)
ax.set_xticks(range(6)); ax.set_xticklabels(variants,fontsize=8)
ax.set_ylabel('Overall CS-4h (%)'); ax.set_ylim(15,20.6); ax.margins(x=0.03)
ax.grid(alpha=.2,axis='y')
for i,(v,x) in enumerate(zip(cs,dd)):
    if x: ax.text(i,v+0.10,f'$d{{=}}{x}$',ha='center',fontsize=7.5)
ax.set_title('Component ablation (bed scale $0.50$, $n{=}30$)')
fig.tight_layout(); fig.savefig(FIG/'trace_ablation.png'); plt.close(fig)

# ---- 6. schedule profile ----
from pcr_coco_icu.simulator import resolve_load_schedule
sch=resolve_load_schedule('second_shock_recovery_timing'); arr=[]; cap=[]
for ph in sch.phases:
    am=ph.arrival_multiplier if ph.arrival_multiplier is not None else 1.0
    rf=ph.resource_fraction if ph.resource_fraction is not None else 1.0
    arr+=[am]*ph.hours; cap+=[rf]*ph.hours
t=np.arange(len(arr))
fig,ax=plt.subplots(figsize=(4.6,2.7))
l1,=ax.step(t,arr,where='post',color=C['pcr'],lw=1.6,label='Arrival multiplier (left)')
ax.set_xlabel('Time (hours)'); ax.set_ylabel('Arrival multiplier',color=C['pcr']); ax.tick_params(axis='y',labelcolor=C['pcr']); ax.set_ylim(0,3.2)
ax2=ax.twinx(); l2,=ax2.step(t,cap,where='post',color=C['base'],lw=1.6,ls='--',label='Capacity fraction (right)')
ax2.set_ylabel('Capacity fraction',color=C['base']); ax2.tick_params(axis='y',labelcolor=C['base']); ax2.set_ylim(0.5,1.05)
h0=0; surge_patch=None
for ph in sch.phases:
    if ph.regime=='surge': surge_patch=ax.axvspan(h0,h0+ph.hours,color=C['orange'],alpha=0.15)
    h0+=ph.hours
import matplotlib.patches as mpatches
handles=[l1,l2]+([mpatches.Patch(color=C['orange'],alpha=0.15,label='Surge phase')] if surge_patch else [])
ax.legend(handles=handles,loc='center right',fontsize=6.8,ncol=1,framealpha=0.9,frameon=True)
ax.set_title('Non-stationary multi-shock load profile')
fig.tight_layout(); fig.savefig(FIG/'trace_schedule.png'); plt.close(fig)

print("ALL 6 FIGURES WRITTEN to", FIG)

# ---- 7. cross-dataset overlay (30-seed d_vs_pcrf, MIMIC-IV vs MIMIC-III) ----
bed=np.array([0.40,0.45,0.50,0.55,0.60,0.65])
cs_iv=np.array([1.33,1.51,1.35,1.20,1.09,0.31]); tp_iv=np.array([-0.13,-0.09,-0.08,-0.07,-0.06,-0.05])
cs_iii=np.array([1.19,1.00,0.97,0.94,0.25,0.17]); tp_iii=np.array([-0.01,-0.02,-0.01,-0.01,-0.02,-0.01])
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
ax[0].axhspan(0.8,1.4,color=C['green'],alpha=0.10); ax[0].axhline(0.8,ls=':',lw=0.8,color=C['green'])
ax[0].plot(bed,cs_iv,'-o',color=C['pcr'],lw=1.8,ms=6,label='MIMIC-IV'); ax[0].plot(bed,cs_iii,'-s',color=C['base'],lw=1.8,ms=5,label='MIMIC-III')
ax[0].text(0.655,0.83,'STRONG ($d\\geq0.8$)',fontsize=6.5,color=C['green'])
ax[0].set_xlabel('Bed scale (capacity)'); ax[0].set_ylabel("CS-4h advantage (Cohen's $d$)"); ax[0].set_title('(a) Critical-timeliness win')
ax[0].legend(loc='lower left'); ax[0].grid(alpha=.25); ax[0].invert_xaxis(); ax[0].set_ylim(0,1.65)
ax[1].axhspan(-0.2,0.2,color=C['gray'],alpha=0.12); ax[1].axhline(0,color=C['gray'],lw=0.6)
ax[1].plot(bed,tp_iv,'-o',color=C['pcr'],lw=1.8,ms=6,label='MIMIC-IV'); ax[1].plot(bed,tp_iii,'-s',color=C['base'],lw=1.8,ms=5,label='MIMIC-III')
ax[1].text(0.655,0.13,'equivalence band',fontsize=6.5,color=C['gray'])
ax[1].set_xlabel('Bed scale (capacity)'); ax[1].set_ylabel("Throughput gap (Cohen's $d$)"); ax[1].set_title('(b) Throughput (equivalent)')
ax[1].legend(loc='lower left'); ax[1].grid(alpha=.25); ax[1].invert_xaxis(); ax[1].set_ylim(-0.5,0.5)
fig.tight_layout(); fig.savefig(FIG/'trace_crossdataset.png'); plt.close(fig)
print("cross-dataset figure written")
