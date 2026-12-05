"""Arrival-profile stress test: empirical hour-of-day arrival pattern vs a uniform 24-h profile.

PCR-COCO vs PCR-First-COCO at bed scale 0.50, 30 seeds x 5 schedules of second_shock_family
(150 paired observations per profile). Only the arrival-hour weighting changes
(PCR_ARRIVAL_MODEL=uniform); schedules, policies and resources are identical.
Reports the paired CS-4h difference with a bootstrap 95% CI, paired d, one-sided permutation p,
and TOST equivalence of throughput (5% margin).
"""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcr_coco_icu.simulator import run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS
from scripts.run_trace_experiment import load_canonical_cohort

SEEDS = int(os.environ.get("ARR_SEEDS", "30"))
BED = float(os.environ.get("ARR_BED", "0.50"))
CSK = "critical_served_within_4h_rate"
THK = "avg_patients_per_hour"
POLICIES = {"pcr_coco": None, "pcr_first_coco": "pcr_first_coco"}

tc = load_canonical_cohort(100000, use_pred_los=True)
scheds = [(m, resolve_load_schedule(m)) for m in resolve_load_schedule_family("second_shock_family")]


def task(t):
    profile, pname, seed, sn, sc = t
    if profile == "uniform":
        os.environ["PCR_ARRIVAL_MODEL"] = "uniform"
    else:
        os.environ.pop("PCR_ARRIVAL_MODEL", None)
    r = run_simulation(hours=336, seed=seed, policy=POLICIES[pname], load_schedule=sc,
                       stress=STRESS_PRESETS["extreme"], collect_timeseries=True, trace_cohort=tc,
                       trace_bed_scale=BED, trace_resample=True, trace_use_pred_los=True)
    return profile, pname, (seed, sn), float(r.get(CSK, 0.0)), float(r.get(THK, 0.0))


def paired_perm(d, nperm=20000, seed=0):
    rng = np.random.default_rng(seed)
    obs = d.mean()
    cnt = sum((rng.choice([-1, 1], size=len(d)) * d).mean() >= obs for _ in range(nperm))
    return (cnt + 1) / (nperm + 1)


def boot_ci(d, nboot=20000, seed=0):
    rng = np.random.default_rng(seed)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)]
    return np.percentile(m, [2.5, 97.5])


def tost(d, margin, alpha=0.05):
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    p = max(stats.t.sf((m + margin) / se, n - 1), stats.t.cdf((m - margin) / se, n - 1))
    return p < alpha, p


if __name__ == "__main__":
    tasks = [(pf, pn, 1000 + s, sn, sc) for pf in ("empirical", "uniform") for pn in POLICIES
             for s in range(SEEDS) for sn, sc in scheds]
    res = {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("ARR_WORKERS", "24"))) as ex:
        for pf, pn, key, c, t in ex.map(task, tasks, chunksize=2):
            res[(pf, pn, key)] = (c, t)
    print("=" * 78 + f"\nARRIVAL-PROFILE STRESS TEST (bed={BED}, {SEEDS} seeds x {len(scheds)} sched)\n" + "=" * 78)
    for pf in ("empirical", "uniform"):
        keys = sorted({k for (p, _, k) in res if p == pf})
        a = np.array([res[(pf, "pcr_coco", k)][0] for k in keys]); b = np.array([res[(pf, "pcr_first_coco", k)][0] for k in keys])
        ta = np.array([res[(pf, "pcr_coco", k)][1] for k in keys]); tb = np.array([res[(pf, "pcr_first_coco", k)][1] for k in keys])
        d = a - b; lo, hi = boot_ci(d)
        eq, pt = tost(ta - tb, 0.05 * tb.mean())
        print(f"\n[{pf}] n={len(keys)} paired obs")
        print(f"  CS-4h: PCR-COCO={a.mean()*100:.2f}%  PCR-First={b.mean()*100:.2f}%  diff={d.mean()*100:+.2f}pp "
              f"[95% CI {lo*100:+.2f},{hi*100:+.2f}]  d={d.mean()/d.std(ddof=1):+.2f}  p={paired_perm(d):.5f}")
        print(f"  Throughput: PCR-COCO={ta.mean():.3f}/h  PCR-First={tb.mean():.3f}/h  diff={(ta-tb).mean():+.3f}/h  "
              f"TOST margin=+-{0.05*tb.mean():.3f}  equivalent={bool(eq)}  p_tost={pt:.4f}")
