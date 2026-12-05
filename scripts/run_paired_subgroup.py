"""Paired subgroup analysis by care unit and admission
type. Complements run_p4_subgroup.py, which runs PCR-COCO alone (10 seeds, no paired test).

This script runs BOTH policies (pcr_coco, pcr_first_coco) at matched seeds
(1000..1029) x the 5 schedules of second_shock_family (= 150 paired observations
per subgroup), bed=0.50 (headline point), using the EXISTING stay-level OOF LOS
predictions / fold assignment (PCR_TRACE_PRED_LOS / PCR_TRACE_OOF_FOLDS env vars,
set by the caller) (plain stay-level KFold). Residual-A (t_dec=24h) throughout, matching every other
headline table.

For each (seed, schedule, policy) replicate: logs all served CRITICAL patients
(age, gender, served<=4h, wait, acuity, pid, group) via simulator._PATIENT_LOG
(PCR_LOG_PATIENT_OUTCOMES=1), joins pid -> first_careunit / admission_type from
trace_cohort_mimiciv.csv, and computes the per-replicate CS-4h rate for each of
8 subgroups (5 care-unit + 3 coarse admission-type, same grouping as the existing
tab:subgroup rows for continuity). Pairing is at the (seed, schedule) level, not
per-patient -- identical convention to run_validation.py's headline comparison.

Statistics per subgroup (PCR-COCO vs PCR-First-COCO): paired one-sided permutation
test, paired Cohen's d, bootstrap 95% CI of the mean delta -- same formulas as
run_validation.py (paired_perm / cohen_d_paired / boot_ci), copied verbatim so this
script has no import-time dependency on that file's module-level execution.
"""
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PCR_LOG_PATIENT_OUTCOMES"] = "1"

import pcr_coco_icu.simulator as S
from pcr_coco_icu.simulator import (
    run_simulation, resolve_load_schedule, resolve_load_schedule_family, STRESS_PRESETS,
)
from scripts.run_trace_experiment import load_canonical_cohort

SEEDS = int(os.environ.get("PAIRED_SEEDS", "30"))
BED = float(os.environ.get("PAIRED_BED", "0.50"))
COHORT_CSV = str(DATA_ROOT / "mimic-iv/Rich/trace_cohort_mimiciv.csv")

POLICIES = {"pcr_coco": None, "pcr_first_coco": "pcr_first_coco"}

CAREUNIT_GROUPS = ["CICU", "MICU", "MICU/SICU", "NeuroICU", "SICU"]
ADMIT_COARSE = {
    "DIRECT EMER.": "emergency", "EW EMER.": "emergency",
    "URGENT": "urgent",
    "ELECTIVE": "elective/observation", "OBSERVATION ADMIT": "elective/observation",
    "SURGICAL SAME DAY ADMISSION": "elective/observation",
    "AMBULATORY OBSERVATION": "elective/observation", "DIRECT OBSERVATION": "elective/observation",
    "EU OBSERVATION": "elective/observation",
}
ADMIT_GROUPS = ["emergency", "urgent", "elective/observation"]


tc = load_canonical_cohort(100000, use_pred_los=True)  # loaded once in the main process;
# ProcessPoolExecutor workers (fork) inherit this via copy-on-write, matching run_validation.py.


def task(t):
    pname, policy, seed, sched_name, sched = t
    S._PATIENT_LOG.clear()
    run_simulation(hours=336, seed=seed, policy=policy, load_schedule=sched,
                   stress=STRESS_PRESETS["extreme"], collect_timeseries=True,
                   trace_cohort=tc, trace_bed_scale=BED, trace_resample=True,
                   trace_use_pred_los=True)
    log = list(S._PATIENT_LOG)
    return pname, seed, sched_name, log


def paired_perm(a, b, nperm=20000, seed=0):
    diff = a - b
    obs = diff.mean()
    rng = np.random.default_rng(seed)
    n = len(diff)
    cnt = 0
    for _ in range(nperm):
        s = rng.choice([-1, 1], size=n)
        if (s * diff).mean() >= obs:
            cnt += 1
    return obs, (cnt + 1) / (nperm + 1)


def cohen_d_paired(a, b):
    d = a - b
    return d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else 0.0


def boot_ci(a, b, nboot=20000, seed=0):
    d = a - b
    rng = np.random.default_rng(seed)
    n = len(d)
    means = [d[rng.integers(0, n, n)].mean() for _ in range(nboot)]
    return d.mean(), np.percentile(means, [2.5, 97.5])


def main():
    cohort = pd.read_csv(COHORT_CSV, usecols=["icustay_id", "admission_type"])
    cohort["pid"] = "T" + cohort["icustay_id"].astype(str)
    pid2admit = dict(zip(cohort.pid, cohort.admission_type))

    scheds = [(m, resolve_load_schedule(m)) for m in resolve_load_schedule_family("second_shock_family")]
    tasks = [(pname, policy, 1000 + s, sn, sc)
             for pname, policy in POLICIES.items()
             for s in range(SEEDS)
             for sn, sc in scheds]

    print(f"{len(POLICIES)} policies x {SEEDS} seeds x {len(scheds)} schedules "
          f"= {len(tasks)} runs, bed={BED}, stay-level OOF (plain KFold)",
          flush=True)

    # subgroup -> policy -> (seed, sched) -> cs4h rate
    rates = defaultdict(lambda: defaultdict(dict))
    n_crit = defaultdict(lambda: defaultdict(dict))

    with ProcessPoolExecutor(max_workers=24) as ex:
        for i, (pname, seed, sched_name, log) in enumerate(ex.map(task, tasks, chunksize=1)):
            key = (seed, sched_name)
            crit = [r for r in log if r[4] == "critical"]
            unit_group = defaultdict(list)
            admit_group = defaultdict(list)
            for r in crit:
                pid, w4, u = r[5], r[2], r[6]
                if u in CAREUNIT_GROUPS:
                    unit_group[u].append(w4)
                a_raw = pid2admit.get(pid)
                a_coarse = ADMIT_COARSE.get(a_raw)
                if a_coarse:
                    admit_group[a_coarse].append(w4)
            for g, vals in unit_group.items():
                rates[g][pname][key] = float(np.mean(vals))
                n_crit[g][pname][key] = len(vals)
            for g, vals in admit_group.items():
                rates[g][pname][key] = float(np.mean(vals))
                n_crit[g][pname][key] = len(vals)
            if (i + 1) % 25 == 0:
                print(f"  ... {i+1}/{len(tasks)} runs done", flush=True)

    print(f"\n{'='*100}\nPAIRED SUBGROUP ANALYSIS (PCR-COCO vs PCR-First-COCO), "
          f"bed={BED}, {SEEDS} seeds x {len(scheds)} sched, critical patients only\n{'='*100}")
    header = f"{'subgroup':24} {'n(crit,tot)':>12} {'PCR-COCO%':>10} {'PCR-First%':>11} {'Delta(pp)':>10} {'95%CI(pp)':>18} {'paired-d':>9} {'perm-p':>8}"
    print(header)
    for group_set, label_ in [(CAREUNIT_GROUPS, "CARE UNIT"), (ADMIT_GROUPS, "ADMISSION TYPE (coarse)")]:
        print(f"\n--- by {label_} ---")
        for g in group_set:
            keys = sorted(set(rates[g]["pcr_coco"]) & set(rates[g]["pcr_first_coco"]))
            if len(keys) < 10:
                print(f"{g:24} too few paired obs ({len(keys)}), skipped")
                continue
            a = np.array([rates[g]["pcr_coco"][k] for k in keys])
            b = np.array([rates[g]["pcr_first_coco"][k] for k in keys])
            ntot = sum(n_crit[g]["pcr_coco"][k] for k in keys)
            obs, p = paired_perm(a, b)
            d = cohen_d_paired(a, b)
            m, ci = boot_ci(a, b)
            print(f"{g:24} {len(keys):>5}/{ntot:>6} {a.mean()*100:>9.1f} {b.mean()*100:>10.1f} "
                  f"{obs*100:>+9.2f} [{ci[0]*100:>+6.2f},{ci[1]*100:>+6.2f}] {d:>+8.2f} {p:>8.5f}")
    print("\nDONE")


if __name__ == "__main__":
    main()
