"""Rank agreement and tail behaviour of the out-of-fold LOS predictions in the allocation cohort.

Reports Spearman rho between predicted and recorded LOS, and how stays longer than 10 days are predicted,
over the decision-eligible stays (recorded LOS >= 24 h; residual-LOS cohort of the primary replay).
Reads only the aggregate OOF prediction file ($PCR_TRACE_PRED_LOS) and the cohort stay ids.
"""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

pred = pd.read_csv(os.environ.get("PCR_TRACE_PRED_LOS", RESULTS / "trace/oof/mimic4_rawL1_oof_los.csv"))
coh = pd.read_csv(DATA_ROOT / "mimic-iv/Rich/trace_cohort_mimiciv.csv", usecols=["icustay_id"])
d = pred[pred.icustay_id.isin(set(coh.icustay_id))].copy()
d["real_h"] = d.real_los_days * 24.0
d["pred_h"] = d.pred_los_days * 24.0
for name, x in [("all stays with predictions", d), ("decision-eligible (recorded LOS >= 24 h)", d[d.real_h >= 24.0])]:
    long_ = x[x.real_h > 240.0]
    print(f"{name}: n={len(x)}  Spearman rho={spearmanr(x.pred_h, x.real_h)[0]:.3f}")
    print(f"  stays > 10 d: n={len(long_)}  mean predicted={long_.pred_h.mean()/24:.1f} d  mean recorded={long_.real_h.mean()/24:.1f} d  "
          f"share underestimated={np.mean(long_.pred_h < long_.real_h):.3f}")
