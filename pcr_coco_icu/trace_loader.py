"""Trace-driven patient loader for PCR-COCO (MIMIC-IV).

This module turns *real* MIMIC-IV ICU stays into a replayable patient stream so
the simulator can run policies on actual records instead of distribution-sampled
synthetic patients. It is the patient *source* for trace-driven experiments; the
allocation/queueing dynamics still come from ``simulator.run_simulation``.

What is real (taken directly from the records):
  - severity      : partial-SOFA computed per stay from the 24h physiology series
  - acuity tier   : derived from real GCS (SOFA fallback)
  - length of stay: real ``icu_los`` (days -> hours)
  - outcome       : real ``hospital_expire_flag`` / ``outcome_type``
  - diagnosis     : real ICD-derived phenotype flags
  - demographics  : real age / gender / ethnicity
  - first unit    : real ``first_careunit``
  - arrival timing: empirical hour-of-day x day-of-week admission pattern

What is reconstructed (and why):
  - Absolute cross-patient arrival ordering is unavailable because MIMIC-IV
    de-identifies dates by shifting each subject to a random multi-decade epoch.
    We therefore drive arrivals from the *real* hour-of-day / day-of-week
    admission distribution rather than from shifted absolute timestamps.

Reserved ``Patient.features`` keys used to carry ground truth through the
simulator without touching the core loop:
  - ``_trace_los_hours`` : real length of stay in hours (read by TraceLOSModel)
  - ``_trace_died``      : real in-hospital mortality 0/1 (read by TraceMortalityModel)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd  # type: ignore
except ImportError:  # pragma: no cover
    pd = None  # type: ignore

from .data_schemas import AcuityTier, Patient
from .models import LOSModel, MortalityModel, Resource
from .calibration import _partial_sofa_severity, _acuity_from_sofa, _fit_mortality_model


# Reserved feature keys (underscore-prefixed so they never collide with model
# feature names used by scoring / LR mortality).
TRACE_LOS_KEY = "_trace_los_hours"
TRACE_DIED_KEY = "_trace_died"
TRACE_PRED_LOS_KEY = "_trace_pred_los_hours"  # Transformer-MoE predicted LOS (scoring)


def residual_los_config():
    """Residual-LOS occupancy settings Default OFF = full LOS."""
    on = os.environ.get("PCR_RESIDUAL_LOS", "0") == "1"
    t_dec = float(os.environ.get("PCR_RESIDUAL_TDEC_H", "24"))
    option = os.environ.get("PCR_RESIDUAL_OPTION", "A").upper()   # A=filter, B=floor
    floor = float(os.environ.get("PCR_RESIDUAL_FLOOR_H", "2"))
    return on, t_dec, option, floor


def to_residual(full_hours, t_dec, option, floor):
    """Convert a full recorded LOS to the residual stay after the decision epoch."""
    r = full_hours - t_dec
    return max(r, floor) if option == "B" else r   # A: caller guarantees full>t_dec

# Map the real ICD-derived dx_* flags to the phenotype labels the scorer /
# LOS / mortality models already understand. Priority order: the first flag set
# wins, falling back to a generic medical phenotype.
_DX_FLAG_TO_PHENOTYPE: List[Tuple[str, str]] = [
    ("dx_sepsis", "sepsis"),
    ("dx_respiratory", "respiratory_failure"),
    ("dx_renal", "renal_failure"),
    ("dx_cardiac", "general_medical"),  # no cardiac phenotype label; keep generic
    ("dx_neuro", "general_medical"),
]

# Columns of the 24h physiology series used for worst-value SOFA aggregation.
# Each maps to the clinically "worst" direction over the stay window.
_WORST_MIN = ["meanbp", "pao2", "platelets", "gcs_total", "spo2"]
_WORST_MAX = ["fio2", "creatinine", "bilirubin_total"]
_SOFA_COLS = _WORST_MIN + _WORST_MAX + ["sysbp", "diasbp", "heartrate", "resprate"]


# ---------------------------------------------------------------------------
# Step 1: real per-stay severity from the physiology series
# ---------------------------------------------------------------------------
def compute_stay_severity(
    rich_csv: str,
    max_rows: Optional[int] = None,
    admit_window_hours: int = 6,
) -> "pd.DataFrame":
    """Aggregate the 24h physiology series to one row per stay and compute
    partial-SOFA severity + arrival acuity.

    Severity uses worst-value-in-window (standard day-1 SOFA). The GCS that
    drives the *arrival* acuity tier is taken from the admission window only
    (first ``admit_window_hours``) so triage priority does not look ahead at
    deterioration that happens later in the stay.

    Args:
        rich_csv: Path to ``Rich/(0) df_mimic_iv.csv`` (per-hour physiology).
        max_rows: Optional cap on rows read (testing).
        admit_window_hours: Hours from ICU admission used for arrival GCS.

    Returns:
        DataFrame indexed by ``icustay_id`` with columns ``severity``,
        ``gcs_admit``, ``acuity``.
    """
    if pd is None:  # pragma: no cover
        raise RuntimeError("pandas is required for trace loading")

    usecols = ["icustay_id", "hr"] + [c for c in _SOFA_COLS]
    df = pd.read_csv(rich_csv, usecols=lambda c: c in usecols, nrows=max_rows)

    # Worst-value reduction per stay (clinically standard SOFA-in-window).
    agg: Dict[str, str] = {c: "min" for c in _WORST_MIN if c in df.columns}
    agg.update({c: "max" for c in _WORST_MAX if c in df.columns})
    for c in ["sysbp", "diasbp", "heartrate", "resprate"]:
        if c in df.columns:
            agg[c] = "median"
    worst = df.groupby("icustay_id", sort=False).agg(agg)
    sev = worst.apply(lambda r: _partial_sofa_severity(r), axis=1)

    # Arrival GCS: worst value within the admission window only (no look-ahead).
    if "hr" in df.columns and "gcs_total" in df.columns:
        adm = df[df["hr"] < admit_window_hours]
        gcs_admit = adm.groupby("icustay_id", sort=False)["gcs_total"].min()
        gcs_admit = gcs_admit.reindex(worst.index)
    else:
        gcs_admit = pd.Series(np.nan, index=worst.index)

    out = pd.DataFrame(
        {
            "severity": sev.astype(float),
            "gcs_admit": gcs_admit.astype(float),
        }
    )
    out["acuity"] = [
        _acuity_from_sofa(float(s), float(g)) for s, g in zip(out["severity"], out["gcs_admit"])
    ]
    return out


# ---------------------------------------------------------------------------
# Step 2: build the real Patient pool
# ---------------------------------------------------------------------------
@dataclass
class TraceCohort:
    """A replayable pool of real ICU stays plus empirical arrival timing."""

    patients: List[Patient]                 # real patients, in admission order
    arrival_hour_weights: np.ndarray        # 24-vector, real hour-of-day shares
    arrival_dow_weights: np.ndarray         # 7-vector, real day-of-week shares
    source_n: int                           # number of stays loaded
    # Mortality risk gradient fitted on THESE real patients (real features ->
    # real in-hospital death). Used by CalibratedMortalityModel at runtime so
    # that the deaths-averted signal is driven by a data-trained risk model.
    mortality_lr: Dict[str, Any] = None     # type: ignore[assignment]
    mortality_by_acuity: Dict[str, float] = None  # type: ignore[assignment]
    mortality_by_severity_bucket: Dict[str, float] = None  # type: ignore[assignment]
    overall_mortality_rate: float = 0.115
    mortality_cv_auc: float = 0.0

    def mean_los_hours(self) -> float:
        vals = [p.features.get(TRACE_LOS_KEY, np.nan) for p in self.patients]
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else 0.0

    def mean_residual_los_hours(self, t_dec: float, option: str, floor: float) -> float:
        """Mean residual LOS (recorded - t_dec) for bed-sizing under residual-LOS."""
        vals = []
        for p in self.patients:
            v = p.features.get(TRACE_LOS_KEY, np.nan)
            if np.isnan(v):
                continue
            r = v - t_dec
            if option == "B":
                r = max(r, floor)
            elif r <= 0:
                continue
            vals.append(r)
        return float(np.mean(vals)) if vals else 0.0


def _phenotype_from_flags(row: Any) -> str:
    for flag, label in _DX_FLAG_TO_PHENOTYPE:
        try:
            if float(row.get(flag, 0)) >= 1.0:
                return label
        except (TypeError, ValueError):
            continue
    return "general_medical"


def _unit_token(first_careunit: Any) -> Optional[str]:
    """Coarse fairness/group token from the real first care unit."""
    if not isinstance(first_careunit, str):
        return None
    u = first_careunit.upper()
    if "MICU" in u and "SICU" in u:
        return "MICU/SICU"
    if "MICU" in u:
        return "MICU"
    if "SICU" in u or "TSICU" in u:
        return "SICU"
    if "CVICU" in u or "CCU" in u or "CARDIAC" in u or "CORONARY" in u:
        return "CICU"
    if "NEURO" in u:
        return "NeuroICU"
    return "Other"


TRACE_OOF_RISK_KEY = "_trace_oof_risk"  # out-of-fold mortality-proxy risk (breach signal)


def _attach_oof_mortality_risk(patients: List[Patient], lr_df: "pd.DataFrame", folds_csv: str) -> float:
    """Fit the mortality proxy per fold and store each stay's held-out risk.

    Same model as ``_fit_mortality_model`` (StandardScaler + LogisticRegression,
    C=1, features severity/age/gender_numeric/acuity_numeric) but fitted on the
    folds that exclude the stay. Returns the pooled out-of-fold AUROC.
    """
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss
    from sklearn.preprocessing import StandardScaler

    fold_df = pd.read_csv(folds_csv)
    fold_of = {int(i): int(f) for i, f in zip(fold_df["icustay_id"], fold_df["fold"])}
    ids = np.array([int(p.pid[1:]) for p in patients])
    missing = [i for i in ids if i not in fold_of]
    if missing:
        raise ValueError(f"{len(missing)} cohort stays absent from fold file {folds_csv}")
    fold = np.array([fold_of[i] for i in ids])

    acu = {"critical": 1.0, "serious": 0.5, "stable": 0.0}
    age = lr_df["age"].astype(float)
    X = np.column_stack([
        lr_df["severity"].astype(float).values,
        age.fillna(age.median()).values,
        lr_df["gender_numeric"].astype(float).fillna(0.5).values,
        lr_df["acuity"].map(acu).fillna(0.0).values,
    ])
    y = lr_df["hospital_expire_flag"].astype(float).values

    oof = np.full(len(y), np.nan)
    for k in np.unique(fold):
        te, tr = fold == k, fold != k
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    assert not np.isnan(oof).any()
    for p, r in zip(patients, oof):
        p.features[TRACE_OOF_RISK_KEY] = float(r)
    auc = float(roc_auc_score(y, oof))
    print(f"[oof-proxy] mortality proxy strict OOF over {len(y)} stays "
          f"(folds={sorted(set(fold.tolist()))}): AUROC={auc:.3f} Brier={brier_score_loss(y, oof):.3f}")
    return auc


def load_trace_cohort(
    cohort_csv: str,
    rich_csv: str,
    *,
    max_stays: Optional[int] = None,
    max_rich_rows: Optional[int] = None,
    pred_los_csv: Optional[str] = None,
    require_pred_los: bool = False,
) -> TraceCohort:
    """Join the curated per-stay cohort with real per-stay severity and build a
    replayable pool of real ``Patient`` objects.

    Args:
        cohort_csv: Path to ``trace_cohort_mimiciv.csv`` (one row per stay).
        rich_csv: Path to ``Rich/(0) df_mimic_iv.csv`` (physiology series).
        max_stays: Optional cap on number of stays (testing).
        max_rich_rows: Optional cap on physiology rows (testing).

    Returns:
        TraceCohort with real patients ordered by real admission hour.
    """
    if pd is None:  # pragma: no cover
        raise RuntimeError("pandas is required for trace loading")

    cohort = pd.read_csv(cohort_csv)
    sev = compute_stay_severity(rich_csv, max_rows=max_rich_rows)

    df = cohort.merge(sev, left_on="icustay_id", right_index=True, how="inner")

    # Optional: join Transformer-MoE predicted LOS and (if required) restrict the
    # cohort to stays that have a prediction — the canonical "trace + Transformer"
    # cohort. require_pred_los=True drops stays without a prediction.
    pred_map: Dict[int, float] = {}
    if pred_los_csv:
        pred_df = pd.read_csv(pred_los_csv, usecols=["icustay_id", "pred_los_days"])
        pred_map = {int(k): float(v) * 24.0
                    for k, v in zip(pred_df["icustay_id"], pred_df["pred_los_days"])}
        if require_pred_los:
            df = df[df["icustay_id"].isin(pred_map)].copy()

    # Residual-LOS occupancy: Option A drops stays shorter than the decision
    # epoch — already discharged at t_dec, not in-unit-decision candidates.
    _res_on, _res_tdec, _res_opt, _res_floor = residual_los_config()
    if _res_on and _res_opt == "A":
        _before = len(df)
        _acu_before = df["acuity"].value_counts().to_dict() if "acuity" in df.columns else {}
        df = df[df["icu_los"] > (_res_tdec / 24.0)].copy()
        _acu_after = df["acuity"].value_counts().to_dict() if "acuity" in df.columns else {}
        print(f"[residual/A] t_dec={_res_tdec}h excluded {_before-len(df)}/{_before} "
              f"retained {len(df)} | acuity before={_acu_before} after={_acu_after}")

    # P1: optional strict out-of-fold restriction (env-gated). When set, replay
    # only stays whose LOS prediction is genuinely held out (predictor test
    # split), i.e. never seen during predictor training.
    _oof = os.environ.get("PCR_TRACE_RESTRICT_IDS")
    if _oof:
        _keep = {int(float(x)) for x in np.load(_oof, allow_pickle=True)}
        df = df[df["icustay_id"].isin(_keep)].copy()

    if max_stays is not None:
        df = df.iloc[:max_stays].copy()

    # Order arrivals within the (de-identified) day by real admit hour, with a
    # stable secondary key so the stream is deterministic.
    if "icu_admit_hour" in df.columns:
        df = df.sort_values(["icu_admit_hour", "icustay_id"]).reset_index(drop=True)

    patients: List[Patient] = []
    for _, row in df.iterrows():
        severity = float(np.clip(row["severity"], 0.01, 0.99))
        acuity = AcuityTier(str(row["acuity"]))
        dx = _phenotype_from_flags(row)

        los_days = float(row["icu_los"])
        los_hours = max(1.0, los_days * 24.0)
        died = int(row.get("hospital_expire_flag", 0) or 0)

        features: Dict[str, float] = {
            TRACE_LOS_KEY: los_hours,
            TRACE_DIED_KEY: float(died),
            "age": float(row.get("age", np.nan)),
        }
        _pred = pred_map.get(int(row["icustay_id"]))
        if _pred is not None:
            features[TRACE_PRED_LOS_KEY] = max(1.0, float(_pred))
        features.update({
            "gender_numeric": 1.0 if str(row.get("gender", "")).upper().startswith("M") else 0.0,
            "severity": severity,
        })
        # carry isolation if the unit implies it (kept conservative: none by default)

        patients.append(
            Patient(
                pid=f"T{int(row['icustay_id'])}",
                acuity_tier=acuity,
                severity_score=severity,
                diagnosis=dx,
                features=features,
                group=_unit_token(row.get("first_careunit")),
            )
        )

    # Empirical arrival timing (real, not date-shifted).
    hour_w = np.ones(24, dtype=float)
    if "icu_admit_hour" in df.columns:
        counts = df["icu_admit_hour"].dropna().astype(int).clip(0, 23).value_counts()
        for h in range(24):
            hour_w[h] = float(counts.get(h, 0))
    hour_w = hour_w / hour_w.sum() if hour_w.sum() > 0 else np.full(24, 1 / 24)

    dow_w = np.ones(7, dtype=float)
    if "icu_admit_dow" in df.columns:
        counts = df["icu_admit_dow"].dropna().astype(int).clip(0, 6).value_counts()
        for d in range(7):
            dow_w[d] = float(counts.get(d, 0))
    dow_w = dow_w / dow_w.sum() if dow_w.sum() > 0 else np.full(7, 1 / 7)

    # Fit the mortality risk gradient on THESE real patients, restricted to the
    # 4 core features the trace Patient actually carries at inference time
    # (severity, age, gender_numeric, acuity) so train/inference features match.
    lr_df = pd.DataFrame(
        {
            "severity": [p.severity_score for p in patients],
            "age": [p.features.get("age", np.nan) for p in patients],
            "gender_numeric": [p.features.get("gender_numeric", 0.5) for p in patients],
            "acuity": [p.acuity_tier.value for p in patients],
            "hospital_expire_flag": [p.features.get(TRACE_DIED_KEY, 0.0) for p in patients],
        }
    )
    lr = _fit_mortality_model(lr_df)
    overall = float(lr_df["hospital_expire_flag"].mean())

    # Strict out-of-fold mortality proxy (env-gated; default OFF keeps the original
    # in-sample behaviour). Each stay's breach-risk comes from a proxy fitted on the
    # OTHER folds only, using the same fold assignment as the OOF LOS predictions.
    _oof_folds = os.environ.get("PCR_TRACE_OOF_FOLDS")
    if _oof_folds:
        lr["cv_auc"] = _attach_oof_mortality_risk(patients, lr_df, _oof_folds)

    # Real bucket rates (fallback if LR unavailable).
    def _bucket(s: float) -> str:
        return "low" if s < 0.33 else ("medium" if s < 0.66 else "high")
    by_sev: Dict[str, float] = {}
    for b in ("low", "medium", "high"):
        m = lr_df[lr_df["severity"].apply(_bucket) == b]["hospital_expire_flag"]
        by_sev[b] = float(m.mean()) if len(m) else overall
    by_acu: Dict[str, float] = {}
    for a in ("critical", "serious", "stable"):
        m = lr_df[lr_df["acuity"] == a]["hospital_expire_flag"]
        by_acu[a] = float(m.mean()) if len(m) else overall

    return TraceCohort(
        patients=patients,
        arrival_hour_weights=hour_w,
        arrival_dow_weights=dow_w,
        source_n=len(patients),
        mortality_lr=lr,
        mortality_by_acuity=by_acu,
        mortality_by_severity_bucket=by_sev,
        overall_mortality_rate=overall,
        mortality_cv_auc=float(lr.get("cv_auc", 0.0)),
    )


# ---------------------------------------------------------------------------
# Step 3: trace-driven LOS / mortality models (read real values off the patient)
# ---------------------------------------------------------------------------
class TraceLOSModel(LOSModel):
    """LOS model that returns each patient's *real* recorded length of stay.

    Falls back to ``fallback_hours`` for any patient lacking a trace value
    (e.g. synthetic warm-up patients), so it is safe to inject globally.
    """

    def __init__(self, fallback_hours: float = 48.0) -> None:
        self.fallback_hours = float(fallback_hours)

    def predict_mean(self, p: Patient, r: Resource) -> float:
        return float(p.features.get(TRACE_LOS_KEY, self.fallback_hours))

    def predict_quantiles(
        self, p: Patient, r: Resource, qs=(0.5, 0.9)
    ) -> Dict[float, float]:
        mean = self.predict_mean(p, r)
        # Real LOS is a point value; expose a mild spread for quantile consumers.
        return {float(q): mean * (0.6 + 0.8 * float(q)) for q in qs}


class TracePredLOSModel(LOSModel):
    """LOS model returning the *Transformer-MoE predicted* LOS (for SCORING).

    Used so the allocation controller scores on a realistic, deployable LOS
    estimate (what is known at admission) rather than the oracle recorded LOS,
    while occupancy dynamics still replay the real stay via ``TraceLOSModel``.
    Falls back to the real recorded LOS, then ``fallback_hours``.
    """

    def __init__(self, fallback_hours: float = 48.0) -> None:
        self.fallback_hours = float(fallback_hours)

    def predict_mean(self, p: Patient, r: Resource) -> float:
        v = p.features.get(TRACE_PRED_LOS_KEY)
        if v is None:
            v = p.features.get(TRACE_LOS_KEY, self.fallback_hours)
        return float(v)

    def predict_quantiles(
        self, p: Patient, r: Resource, qs=(0.5, 0.9)
    ) -> Dict[float, float]:
        mean = self.predict_mean(p, r)
        return {float(q): mean * (0.6 + 0.8 * float(q)) for q in qs}


class TraceMortalityModel(MortalityModel):
    """Mortality model anchored to each patient's *real* outcome.

    Baseline risk is the factual in-hospital mortality (0/1) softened toward a
    small band so the delay-response remains informative. The delay->mortality
    *slope* is a modeled component (the counterfactual effect of allocation
    delay is not observable in a single recorded trajectory); document it as
    such in the paper.
    """

    def __init__(
        self,
        delay_slope_per_hour: float = 0.01,
        max_delay_excess: float = 0.25,
        soft_band: float = 0.05,
    ) -> None:
        self.delay_slope_per_hour = float(delay_slope_per_hour)
        self.max_delay_excess = float(max_delay_excess)
        self.soft_band = float(soft_band)

    def _baseline(self, p: Patient) -> float:
        died = float(p.features.get(TRACE_DIED_KEY, 0.0))
        # Soften 0/1 toward a band but keep it dominated by the real outcome.
        return float(np.clip(died * (1.0 - self.soft_band) + (1.0 - died) * self.soft_band,
                             0.0, 1.0))

    def predict_baseline(self, p: Patient) -> float:
        return self._baseline(p)

    def predict_treated(self, p: Patient, delay_min: float) -> float:
        base = self._baseline(p)
        delay_h = max(0.0, float(delay_min) / 60.0)
        excess = min(self.max_delay_excess,
                     self.delay_slope_per_hour * delay_h * (0.5 + p.severity_score))
        return float(np.clip(base + excess, 0.0, 1.0))

    def predict_quantiles(self, p: Patient, delay_min: float, qs=(0.85, 0.95)):
        m = self.predict_treated(p, delay_min)
        return {float(q): float(np.clip(m + (float(q) - 0.5) * self.soft_band, 0.0, 1.0))
                for q in qs}
