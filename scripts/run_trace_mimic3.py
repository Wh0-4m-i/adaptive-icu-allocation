"""Cross-dataset replication on MIMIC-III: same trace-driven allocation pipeline,
MIMIC-III cohort + MIMIC-III Transformer-MoE LOS. Overrides dataset paths then
reuses run_trace_experiment machinery (crit-exempt is the code default)."""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys, argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import scripts.run_trace_experiment as R
R.COH=str(DATA_ROOT / "mimic-iii/Rich/trace_cohort_mimiciii.csv")
R.RICH=str(DATA_ROOT / "mimic-iii/Rich/(0) df_mimic_iii.csv")
import os
# PCR_TRACE_PRED_LOS: strict out-of-fold LOS predictions (default = original in-sample file)
R.PRED_LOS=os.environ.get("PCR_TRACE_PRED_LOS",str(RESULTS / "trace/transformer_moe_los_mimiciii.csv"))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--beds",default="0.45,0.50,0.55,0.60")
    ap.add_argument("--seeds",type=int,default=12); ap.add_argument("--max-stays",type=int,default=100000)
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        tc=R.load_canonical_cohort(100000,use_pred_los=True)
        print(f"SMOKE OK: cohort n={tc.source_n}, mean_los_h={tc.mean_los_hours():.1f}, LR-AUC={tc.mortality_cv_auc:.3f}")
    else:
        beds=[float(x) for x in a.beds.split(",")]
        R.collapse_sweep(beds, family="second_shock_family", n_seeds=a.seeds, hours=336,
                         max_stays=a.max_stays, stress_preset="extreme", use_pred_los=True, resample=True)
