# Data access and expected inputs

**No patient-level data, per-stay predictions, fold assignments, or trained weights are distributed.**
MIMIC-III, MIMIC-IV and eICU-CRD require credentialed PhysioNet access and a signed data use agreement:
<https://physionet.org/>. Obtain access yourself, then build the tables below.

Place files under `data/` (or set `PCR_DATA_ROOT`). File names are the ones the code reads.

| Path under `PCR_DATA_ROOT` | Consumer | Required columns |
|---|---|---|
| `mimic-iv/(14) df_mimic_iv_model_regression.csv` | LOS model (24 h x 11 channels + static) | `icustay_id, hr, heartrate, tempc, gender, age, ethnicity, icu_los, glucose, hemoglobin, potassium, sodium, sysbp, diasbp, meanbp, resprate, spo2` |
| `mimic-iv/Rich/(0) df_mimic_iv.csv` | per-stay severity / acuity (SOFA-component based) | `icustay_id, hr, ...` vitals, GCS (`gcs_total/motor/verbal/eye`), blood gas, `fio2`, `creatinine, bun, lactate, platelets, wbc, inr, bilirubin_total, ...` (see `pcr_coco_icu/trace_loader.py::compute_stay_severity`) |
| `mimic-iv/Rich/trace_cohort_mimiciv.csv` | replay cohort, one row per stay | `icustay_id, subject_id, hadm_id, icu_intime, icu_outtime, icu_los, admittime, icu_admit_hour, outcome_type, hospital_expire_flag, first_careunit, curr_service, age, gender, ethnicity, admission_type, num_diagnoses, dx_*` |
| `mimic-iii/Regression/(9) df_mimic_iii_regression_model.csv`, `mimic-iii/Rich/(0) df_mimic_iii.csv`, `mimic-iii/Rich/trace_cohort_mimiciii.csv` | MIMIC-III counterparts | same schema |
| `eicu/(10) df_eicu_model_regression.csv` | LOS benchmarking only | same channel schema |

Expected sizes (paper): MIMIC-IV 60,804 extracted stays (60,371 with predictions; 53,023 decision-eligible after the 24 h
assessment filter); MIMIC-III 51,366 / 51,309 / 44,379; eICU 187,484.

The SQL / notebook extraction that creates these CSVs from the raw PhysioNet tables is **not included** in this
release (it ran in private notebooks next to the credentialed data). The schemas above are what the code consumes.
Row counts printed by the loaders (`[residual/A] ... retained 53023`) let you check your extraction against the paper.
