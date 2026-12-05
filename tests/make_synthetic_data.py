"""Generate a small synthetic ICU cohort with the same schema as the PhysioNet-derived CSVs.

The data are random numbers: they exercise the code path (cohort loading, severity / acuity,
out-of-fold mortality proxy, replay, policies), not clinical behaviour.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def make(out_dir, n_stays=600, seed=0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids = np.arange(30000000, 30000000 + n_stays)
    los = np.clip(rng.lognormal(0.9, 0.7, n_stays), 1.05, 40.0)  # days, all >= 24 h
    sick = rng.beta(0.8, 2.5, n_stays)
    died = (rng.random(n_stays) < 0.05 + 0.5 * sick * 0.4).astype(int)
    units = rng.choice(["MICU", "SICU", "CICU", "NeuroICU", "MICU/SICU"], n_stays)

    cohort = pd.DataFrame({
        "icustay_id": ids, "subject_id": 10000 + np.arange(n_stays),
        "hadm_id": 20000 + np.arange(n_stays),
        "icu_los": los, "icu_admit_hour": rng.integers(0, 24, n_stays),
        "icu_admit_dow": rng.integers(0, 7, n_stays),
        "is_weekend": rng.integers(0, 2, n_stays),
        "hours_icu_to_outcome": los * 24, "outcome_type": np.where(died == 1, "death", "discharge"),
        "hospital_expire_flag": died, "first_careunit": units, "curr_service": "MED",
        "age": rng.integers(25, 90, n_stays), "gender": rng.choice(["M", "F"], n_stays),
        "ethnicity": "WHITE", "insurance": "Medicare", "marital_status": "MARRIED",
        "admission_type": rng.choice(["EW EMER.", "URGENT", "ELECTIVE"], n_stays),
        "num_diagnoses": rng.integers(1, 20, n_stays),
        "dx_sepsis": rng.integers(0, 2, n_stays), "dx_respiratory": rng.integers(0, 2, n_stays),
        "dx_renal": rng.integers(0, 2, n_stays), "dx_cardiac": rng.integers(0, 2, n_stays),
        "dx_neuro": rng.integers(0, 2, n_stays),
    })
    cohort.to_csv(out / "trace_cohort.csv", index=False)

    rows = []
    for i, sid in enumerate(ids):
        s = sick[i]
        for hr in range(24):
            rows.append(dict(
                icustay_id=sid, hr=hr, gcs_total=int(np.clip(round(15 - 11 * s + rng.normal(0, 1)), 3, 15)),
                meanbp=70 - 35 * s + rng.normal(0, 5), sysbp=115 - 40 * s + rng.normal(0, 8),
                diasbp=65 - 20 * s + rng.normal(0, 5), heartrate=80 + 40 * s + rng.normal(0, 6),
                resprate=16 + 12 * s + rng.normal(0, 2), spo2=98 - 10 * s + rng.normal(0, 1),
                creatinine=0.9 + 4 * s + abs(rng.normal(0, 0.2)), platelets=250 - 200 * s + rng.normal(0, 20),
                bilirubin_total=0.6 + 6 * s + abs(rng.normal(0, 0.2)), pao2=95 - 40 * s + rng.normal(0, 5),
                fio2=0.21 + 0.6 * s, lactate=1 + 6 * s + abs(rng.normal(0, 0.3)),
            ))
    pd.DataFrame(rows).to_csv(out / "rich.csv", index=False)

    pred = pd.DataFrame({"icustay_id": ids, "pred_los_days": np.clip(los + rng.normal(0, 1.2, n_stays), 0.2, None)})
    pred.to_csv(out / "pred_los.csv", index=False)
    folds = pd.DataFrame({"icustay_id": ids, "fold": rng.integers(1, 6, n_stays), "real_los_days": los})
    folds.to_csv(out / "fold_assignment.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    print(make(sys.argv[1] if len(sys.argv) > 1 else "synthetic_data"))
