"""Full per-policy CS-4h/throughput breakdown at bed=0.50 (Variant B OOF), for tab:baselines.
p2_baselines.log only covers the 5 adaptive-comparison policies (tab:adaptive); this
script reports ALL policies in POLICIES (tab:baselines: clinical/scheduling/static/adaptive)."""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.run_trace_experiment import run, load_canonical_cohort, cohen_d, label, POLICIES

BED = 0.50; SEEDS = 30
tc = load_canonical_cohort(100000, use_pred_los=True)
agg, _, _ = run(family="second_shock_family", n_seeds=SEEDS, hours=336, max_stays=100000,
                stress_preset="extreme", mode="trace", bed_scale=BED,
                cohort_override=tc, quiet=False, use_pred_los=True, resample=True)

pc = agg["pcr_coco"]
print(f"\n{'policy':20} {'CS-4h(%)':>9} {'Thrpt(/h)':>10} {'Gain(pp)':>9}")
for p in POLICIES:
    if p is None:
        continue
    a = agg[label(p)]
    cs4 = np.mean(a["critical_served_within_4h_rate"]) * 100
    thr = np.mean(a["avg_patients_per_hour"])
    gain = np.mean(pc["critical_served_within_4h_rate"]) * 100 - cs4
    print(f"{label(p):20} {cs4:9.2f} {thr:10.3f} {gain:9.2f}")
print(f"{'pcr_coco (ours)':20} {np.mean(pc['critical_served_within_4h_rate'])*100:9.2f} "
      f"{np.mean(pc['avg_patients_per_hour']):10.3f} {'--':>9}")
