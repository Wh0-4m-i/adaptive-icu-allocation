"""Calibrate PCR-COCO simulation parameters from MIMIC-III data.

Reads two MIMIC-III CSVs (Rich and Regression/COCO) and fits distributions
for arrival rates, severity, acuity, LOS, mortality, and diagnosis proportions.

v2 improvements:
  - Partial-SOFA severity (6 organ subsystems)
  - Clinical phenotype classification (labs + vitals rules)
  - Logistic-regression mortality with 5-fold stratified CV
  - 5-bucket LOS with MLE + KS goodness-of-fit
  - Per-stay aggregation for lab coverage boost
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd  # type: ignore
except ImportError:  # pragma: no cover
    pd = None  # type: ignore

try:
    from scipy.stats import beta as beta_dist, lognorm  # type: ignore
except ImportError:  # pragma: no cover
    beta_dist = None  # type: ignore
    lognorm = None  # type: ignore


# ---------------------------------------------------------------------------
# Phenotype labels used across the package
# ---------------------------------------------------------------------------
PHENOTYPE_LABELS = [
    "sepsis",
    "respiratory_failure",
    "renal_failure",
    "hepatic_failure",
    "coagulopathy",
    "post_op",
    "general_medical",
]

# Old admission-type keys for backward compatibility mapping
_LEGACY_DIAGNOSIS_MAP = {
    "EMERGENCY": "sepsis",
    "ELECTIVE": "post_op",
    "URGENT": "general_medical",
    "NEWBORN": "general_medical",
}


@dataclass
class CalibratedProfile:
    """Fitted parameters extracted from MIMIC-III data.

    Attributes:
        arrival_rates_by_hour: 24-element array of mean arrival rates per hour.
        severity_beta_a: Beta distribution shape parameter a for severity.
        severity_beta_b: Beta distribution shape parameter b for severity.
        acuity_fractions: Dict mapping acuity tier name to fraction.
        los_lognormal_params: Dict mapping severity bucket to (mu, sigma) pairs.
        mortality_by_acuity: Dict mapping acuity tier name to mortality rate.
        mortality_by_severity_bucket: Dict mapping severity bucket to mortality rate.
        overall_mortality_rate: Overall mortality rate across all patients.
        diagnosis_proportions: Dict mapping phenotype label to fraction.
        source_n_patients: Number of unique patients in source data.
        recommended_resources_per_unit: From Little's Law.

        # v2 fields — LR mortality
        mortality_lr_coefficients: Logistic regression coefficients [intercept, ...].
        mortality_lr_feature_names: Feature names including "intercept".
        mortality_lr_scaler_mean: StandardScaler mean per feature.
        mortality_lr_scaler_scale: StandardScaler scale per feature.
        mortality_cv_auc: Cross-validated AUC.
        mortality_cv_brier: Cross-validated Brier score.

        # v2 fields — demographics
        age_mean: Mean age in years.
        age_std: Std-dev of age.
        male_fraction: Fraction of male patients.

        # v2 fields — 5-bucket LOS
        los_lognormal_params_5: 5-bucket LOS lognormal params.
        los_ks_pvalues: KS test p-values per bucket.
    """

    arrival_rates_by_hour: List[float] = field(default_factory=lambda: [1.0] * 24)
    severity_beta_a: float = 2.0
    severity_beta_b: float = 5.0
    acuity_fractions: Dict[str, float] = field(
        default_factory=lambda: {"critical": 0.16, "serious": 0.11, "stable": 0.73}
    )
    los_lognormal_params: Dict[str, List[float]] = field(
        default_factory=lambda: {
            "low": [3.0, 0.8],
            "medium": [3.8, 0.9],
            "high": [4.3, 1.0],
        }
    )
    mortality_by_acuity: Dict[str, float] = field(
        default_factory=lambda: {"critical": 0.25, "serious": 0.12, "stable": 0.05}
    )
    mortality_by_severity_bucket: Dict[str, float] = field(
        default_factory=lambda: {"low": 0.05, "medium": 0.10, "high": 0.22}
    )
    overall_mortality_rate: float = 0.116
    diagnosis_proportions: Dict[str, float] = field(
        default_factory=lambda: {
            "sepsis": 0.30,
            "respiratory_failure": 0.15,
            "renal_failure": 0.10,
            "hepatic_failure": 0.03,
            "coagulopathy": 0.05,
            "post_op": 0.20,
            "general_medical": 0.17,
        }
    )
    source_n_patients: int = 0
    recommended_resources_per_unit: int = 0

    # v2 — LR mortality
    mortality_lr_coefficients: List[float] = field(default_factory=list)
    mortality_lr_feature_names: List[str] = field(default_factory=list)
    mortality_lr_scaler_mean: List[float] = field(default_factory=list)
    mortality_lr_scaler_scale: List[float] = field(default_factory=list)
    mortality_cv_auc: float = 0.0
    mortality_cv_brier: float = 0.0

    # v2 — demographics
    age_mean: float = 63.0
    age_std: float = 17.0
    male_fraction: float = 0.56

    # v2 — 5-bucket LOS
    los_lognormal_params_5: Dict[str, List[float]] = field(default_factory=dict)
    los_ks_pvalues: Dict[str, float] = field(default_factory=dict)


# ===================================================================
# Helper utilities
# ===================================================================

def _val_above(row: Any, col: str, threshold: float) -> bool:
    """Return True if row[col] exists, is not NaN, and is > threshold."""
    v = row.get(col, np.nan) if hasattr(row, "get") else getattr(row, col, np.nan)
    try:
        return bool(not np.isnan(v) and v > threshold)
    except (TypeError, ValueError):
        return False


def _val_below(row: Any, col: str, threshold: float) -> bool:
    """Return True if row[col] exists, is not NaN, and is < threshold."""
    v = row.get(col, np.nan) if hasattr(row, "get") else getattr(row, col, np.nan)
    try:
        return bool(not np.isnan(v) and v < threshold)
    except (TypeError, ValueError):
        return False


def _safe_val(row: Any, col: str) -> float:
    """Return numeric value or NaN."""
    v = row.get(col, np.nan) if hasattr(row, "get") else getattr(row, col, np.nan)
    try:
        return float(v) if not np.isnan(float(v)) else np.nan
    except (TypeError, ValueError):
        return np.nan


# ===================================================================
# Step 1: Per-stay aggregation
# ===================================================================

def _aggregate_per_stay(df: "pd.DataFrame") -> "pd.DataFrame":
    """Collapse multi-row time-series to one row per icustay_id.

    Takes the first non-NaN value per column for each stay.
    This raises lab coverage from ~8% (single-row) to ~85% (per-stay).
    """
    if pd is None:
        raise ImportError("pandas is required")
    if "icustay_id" not in df.columns:
        return df
    return df.groupby("icustay_id", sort=False).first().reset_index()


# ===================================================================
# Step 2: Partial-SOFA Severity
# ===================================================================

def _sofa_cardiovascular(row: Any) -> Optional[int]:
    """SOFA cardiovascular subscore from MAP."""
    mbp = _safe_val(row, "meanbp")
    if np.isnan(mbp):
        sbp = _safe_val(row, "sysbp")
        dbp = _safe_val(row, "diasbp") if hasattr(row, "get") and "diasbp" in (row.index if hasattr(row, "index") else []) else np.nan
        if not np.isnan(sbp) and not np.isnan(dbp):
            mbp = (sbp + 2 * dbp) / 3.0
        elif not np.isnan(sbp):
            mbp = sbp * 0.66  # rough estimate
    if np.isnan(mbp):
        return None
    if mbp < 70:
        return 1
    return 0


def _sofa_respiratory(row: Any) -> Optional[int]:
    """SOFA respiratory subscore from PaO2/FiO2 ratio or SpO2 fallback."""
    pao2 = _safe_val(row, "pao2")
    fio2 = _safe_val(row, "fio2")
    if not np.isnan(pao2) and not np.isnan(fio2) and fio2 > 0:
        pf = pao2 / fio2
        if fio2 <= 1.0:
            pf = pao2 / fio2
        else:
            pf = pao2 / (fio2 / 100.0)
        if pf < 100:
            return 4
        if pf < 200:
            return 3
        if pf < 300:
            return 2
        if pf < 400:
            return 1
        return 0
    # Fallback: SpO2
    spo2 = _safe_val(row, "spo2")
    if not np.isnan(spo2):
        if spo2 < 85:
            return 3
        if spo2 < 90:
            return 2
        if spo2 < 95:
            return 1
        return 0
    return None


def _sofa_renal(row: Any) -> Optional[int]:
    """SOFA renal subscore from creatinine."""
    cr = _safe_val(row, "creatinine")
    if np.isnan(cr):
        return None
    if cr >= 5.0:
        return 4
    if cr >= 3.5:
        return 3
    if cr >= 2.0:
        return 2
    if cr >= 1.2:
        return 1
    return 0


def _sofa_hepatic(row: Any) -> Optional[int]:
    """SOFA hepatic subscore from bilirubin."""
    bil = _safe_val(row, "bilirubin_total")
    if np.isnan(bil):
        return None
    if bil >= 12.0:
        return 4
    if bil >= 6.0:
        return 3
    if bil >= 2.0:
        return 2
    if bil >= 1.2:
        return 1
    return 0


def _sofa_coagulation(row: Any) -> Optional[int]:
    """SOFA coagulation subscore from platelets."""
    plt_val = _safe_val(row, "platelets")
    if np.isnan(plt_val):
        return None
    if plt_val < 20:
        return 4
    if plt_val < 50:
        return 3
    if plt_val < 100:
        return 2
    if plt_val < 150:
        return 1
    return 0


def _sofa_neurological(row: Any) -> Optional[int]:
    """SOFA neurological subscore from GCS."""
    gcs = _safe_val(row, "gcs_total")
    if np.isnan(gcs):
        return None
    if gcs < 6:
        return 4
    if gcs < 10:
        return 3
    if gcs < 13:
        return 2
    if gcs < 15:
        return 1
    return 0


def _partial_sofa_severity(row: Any) -> float:
    """Compute partial SOFA severity score in [0, 1].

    Returns sum(available_subscores) / (4 * n_available).
    Falls back to old vitals-deviation method if zero components available.
    """
    components = [
        _sofa_cardiovascular(row),
        _sofa_respiratory(row),
        _sofa_renal(row),
        _sofa_hepatic(row),
        _sofa_coagulation(row),
        _sofa_neurological(row),
    ]
    available = [c for c in components if c is not None]
    if not available:
        return _severity_from_vitals(row)
    total = sum(available)
    max_possible = 4 * len(available)
    return float(np.clip(total / max_possible, 0.01, 0.99))


def _severity_from_vitals(row: Any) -> float:
    """Legacy: composite severity score from normalized vitals.

    Uses HR, RR, SBP, MAP, SpO2, GCS — averaged into [0, 1].
    Used as fallback when no SOFA components are available.
    """
    scores = []

    hr = _safe_val(row, "heartrate")
    if not np.isnan(hr):
        scores.append(np.clip(abs(hr - 80) / 60, 0, 1))

    rr = _safe_val(row, "resprate")
    if not np.isnan(rr):
        scores.append(np.clip(abs(rr - 16) / 20, 0, 1))

    sbp = _safe_val(row, "sysbp")
    if not np.isnan(sbp):
        scores.append(np.clip(abs(sbp - 115) / 60, 0, 1))

    mbp = _safe_val(row, "meanbp")
    if not np.isnan(mbp):
        scores.append(np.clip(abs(mbp - 87.5) / 40, 0, 1))

    spo2 = _safe_val(row, "spo2")
    if not np.isnan(spo2):
        scores.append(np.clip((100 - spo2) / 15, 0, 1))

    gcs = _safe_val(row, "gcs_total")
    if not np.isnan(gcs):
        scores.append(np.clip((15 - gcs) / 12, 0, 1))

    if not scores:
        return 0.5
    return float(np.clip(np.mean(scores), 0.01, 0.99))


def _severity_bucket(sev: float) -> str:
    """Map severity score to 3-bucket: low (<0.33), medium (0.33-0.66), high (>=0.66)."""
    if sev < 0.33:
        return "low"
    if sev < 0.66:
        return "medium"
    return "high"


def _severity_bucket_5(sev: float) -> str:
    """Map severity to 5 buckets."""
    if sev < 0.2:
        return "very_low"
    if sev < 0.4:
        return "low"
    if sev < 0.6:
        return "medium"
    if sev < 0.8:
        return "high"
    return "very_high"


# ===================================================================
# Step 2b: Acuity from SOFA
# ===================================================================

def _acuity_from_gcs(gcs: float) -> str:
    """Legacy: Map GCS to acuity tier."""
    if np.isnan(gcs):
        return "stable"
    if gcs <= 8:
        return "critical"
    if gcs <= 12:
        return "serious"
    return "stable"


def _acuity_from_sofa(severity: float, gcs: float) -> str:
    """Determine acuity from GCS (preferred) or SOFA severity fallback."""
    if not np.isnan(gcs):
        return _acuity_from_gcs(gcs)
    # Fallback to severity thresholds
    if severity >= 0.6:
        return "critical"
    if severity >= 0.3:
        return "serious"
    return "stable"


# ===================================================================
# Step 3: Clinical Phenotyping
# ===================================================================

def _classify_phenotype(row: Any) -> str:
    """Rule-based clinical phenotype classification from labs and vitals.

    Checked in priority order; first match wins.
    Missing values are treated as 'not meeting criterion' (safe default).
    """
    # Sepsis: lactate>2 OR (WBC>12 or WBC<4) AND (HR>90 or SBP<90)
    lactate_high = _val_above(row, "lactate", 2.0)
    wbc_abnormal = _val_above(row, "wbc", 12.0) or _val_below(row, "wbc", 4.0)
    sirs_signs = _val_above(row, "heartrate", 90.0) or _val_below(row, "sysbp", 90.0)
    if lactate_high or (wbc_abnormal and sirs_signs):
        return "sepsis"

    # Respiratory failure: SpO2<92 OR PaO2<60 OR PaCO2>50
    if _val_below(row, "spo2", 92.0) or _val_below(row, "pao2", 60.0) or _val_above(row, "paco2", 50.0):
        return "respiratory_failure"

    # Renal failure: creatinine>2 OR BUN>40
    if _val_above(row, "creatinine", 2.0) or _val_above(row, "bun", 40.0):
        return "renal_failure"

    # Hepatic failure: bilirubin>2 AND INR>1.5
    if _val_above(row, "bilirubin_total", 2.0) and _val_above(row, "inr", 1.5):
        return "hepatic_failure"

    # Coagulopathy: platelets<100 OR INR>2
    if _val_below(row, "platelets", 100.0) or _val_above(row, "inr", 2.0):
        return "coagulopathy"

    # Post-op: admission_type == "ELECTIVE"
    admit_type = row.get("admission_type", "") if hasattr(row, "get") else getattr(row, "admission_type", "")
    if str(admit_type).upper() == "ELECTIVE":
        return "post_op"

    return "general_medical"


# ===================================================================
# Step 4: Mortality Logistic Regression
# ===================================================================

def _fit_mortality_model(
    df: "pd.DataFrame",
    n_folds: int = 5,
) -> Dict[str, Any]:
    """Train logistic regression with stratified CV for mortality.

    Features:
      - Core policy state: severity, age, gender_numeric, acuity_numeric
      - First-24h physiology: HR, RR, SBP/DBP/MAP, SpO2, temperature
      - First-24h chemistry: glucose, hemoglobin, potassium, sodium

    Returns dict with coefficients, scaler params, CV metrics, and
    legacy bucket-based rates for backward compatibility.
    """
    if pd is None:
        raise ImportError("pandas required")

    result: Dict[str, Any] = {
        "coefficients": [],
        "feature_names": [],
        "scaler_mean": [],
        "scaler_scale": [],
        "cv_auc": 0.0,
        "cv_brier": 0.0,
    }

    # Prepare features
    required = ["severity", "hospital_expire_flag"]
    for col in required:
        if col not in df.columns:
            return result

    sub = df[["severity", "hospital_expire_flag"]].copy()
    sub["hospital_expire_flag"] = sub["hospital_expire_flag"].fillna(0).astype(float)

    # Age
    if "age" in df.columns:
        sub["age"] = df["age"].fillna(df["age"].median())
    else:
        sub["age"] = 63.0

    # Gender
    if "gender_numeric" in df.columns:
        sub["gender_numeric"] = df["gender_numeric"].fillna(0.5)
    elif "gender" in df.columns:
        sub["gender_numeric"] = df["gender"].map({"M": 1.0, "F": 0.0}).fillna(0.5)
    else:
        sub["gender_numeric"] = 0.5

    # Acuity numeric
    if "acuity" in df.columns:
        acu_map = {"critical": 1.0, "serious": 0.5, "stable": 0.0}
        sub["acuity_numeric"] = df["acuity"].map(acu_map).fillna(0.0)
    else:
        sub["acuity_numeric"] = sub["severity"].apply(
            lambda s: 1.0 if s >= 0.6 else (0.5 if s >= 0.3 else 0.0)
        )

    optional_feature_cols = [
        "heartrate",
        "resprate",
        "sysbp",
        "diasbp",
        "meanbp",
        "spo2",
        "tempc",
        "glucose",
        "hemoglobin",
        "potassium",
        "sodium",
    ]
    for col in optional_feature_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if not series.notna().any():
            continue
        sub[col] = series.fillna(series.median())

    sub = sub.dropna(subset=["severity"])
    if len(sub) < 50:
        return result

    feature_cols = ["severity", "age", "gender_numeric", "acuity_numeric"] + [
        col for col in optional_feature_cols if col in sub.columns
    ]
    X = sub[feature_cols].values.astype(float)
    y = sub["hospital_expire_flag"].values.astype(float)

    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.model_selection import StratifiedKFold  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore
        from sklearn.metrics import roc_auc_score, brier_score_loss  # type: ignore
    except ImportError:
        return result

    # Full fit for coefficients
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lr = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr.fit(X_scaled, y)

    result["coefficients"] = [float(lr.intercept_[0])] + [float(c) for c in lr.coef_[0]]
    result["feature_names"] = ["intercept"] + feature_cols
    result["scaler_mean"] = [float(m) for m in scaler.mean_]
    result["scaler_scale"] = [float(s) for s in scaler.scale_]

    # Cross-validation
    aucs = []
    briers = []
    skf = StratifiedKFold(n_splits=min(n_folds, max(2, int(y.sum()))), shuffle=True, random_state=42)
    try:
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)
            clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_tr_s, y_tr)
            y_prob = clf.predict_proba(X_te_s)[:, 1]
            if len(np.unique(y_te)) > 1:
                aucs.append(float(roc_auc_score(y_te, y_prob)))
            briers.append(float(brier_score_loss(y_te, y_prob)))
    except Exception:
        pass

    result["cv_auc"] = float(np.mean(aucs)) if aucs else 0.0
    result["cv_brier"] = float(np.mean(briers)) if briers else 0.0

    return result


# ===================================================================
# Step 5: LOS Fit with GoF
# ===================================================================

def _fit_los_bucket(data: np.ndarray) -> Tuple[float, float, float]:
    """Fit lognormal to data via MLE. Returns (mu, sigma, ks_pvalue).

    Also tries gamma fit; keeps whichever has better KS p-value.
    Converts gamma to equivalent lognormal params if gamma wins.
    """
    if len(data) < 10:
        return (3.0, 0.8, 0.0)

    data = data[data > 0]
    if len(data) < 10:
        return (3.0, 0.8, 0.0)

    try:
        from scipy.stats import lognorm as lognorm_dist, gamma as gamma_dist, kstest  # type: ignore
    except ImportError:
        log_d = np.log(data)
        return (float(np.mean(log_d)), float(max(0.1, np.std(log_d))), 0.0)

    # Lognormal MLE
    shape_ln, loc_ln, scale_ln = lognorm_dist.fit(data, floc=0)
    mu_ln = float(np.log(scale_ln))
    sigma_ln = float(shape_ln)
    _, ks_p_ln = kstest(data, "lognorm", args=(shape_ln, loc_ln, scale_ln))

    # Gamma MLE
    try:
        a_g, loc_g, scale_g = gamma_dist.fit(data, floc=0)
        _, ks_p_g = kstest(data, "gamma", args=(a_g, loc_g, scale_g))
    except Exception:
        ks_p_g = -1.0

    if ks_p_g > ks_p_ln:
        # Gamma wins — convert to equivalent lognormal via moment matching
        gamma_mean = a_g * scale_g
        gamma_var = a_g * scale_g ** 2
        if gamma_mean > 0 and gamma_var > 0:
            sigma2 = np.log(1 + gamma_var / gamma_mean ** 2)
            mu_eq = np.log(gamma_mean) - sigma2 / 2
            sigma_eq = np.sqrt(sigma2)
            return (float(mu_eq), float(max(0.1, sigma_eq)), float(ks_p_g))
        return (mu_ln, max(0.1, sigma_ln), float(ks_p_ln))

    return (mu_ln, max(0.1, sigma_ln), float(ks_p_ln))


# ===================================================================
# Main calibration entry point
# ===================================================================

def calibrate_from_mimic(
    rich_csv: str,
    coco_csv: str,
    max_rows: Optional[int] = None,
    diagnostics_dir: Optional[str] = None,
) -> CalibratedProfile:
    """Read MIMIC-III CSVs and fit calibration parameters.

    Args:
        rich_csv: Path to Rich/(0) df_mimic_iii.csv with admit_hour, gcs_total,
                  admission_type, and vital signs + labs.
        coco_csv: Path to Regression/(11) df_mimic_iii_for_coco.csv with
                  hospital_expire_flag and icu_los.
        max_rows: Optional limit on rows to read (for testing).
        diagnostics_dir: If set, save diagnostic plots here.

    Returns:
        CalibratedProfile with fitted parameters.
    """
    if pd is None:
        raise ImportError("pandas is required for calibration")

    # --- Read Rich CSV ---
    rich_base_cols = [
        "icustay_id", "hr", "admit_hour", "gcs_total", "admission_type",
        "heartrate", "resprate", "sysbp", "meanbp", "spo2",
    ]
    rich_lab_cols = [
        "creatinine", "platelets", "bilirubin_total", "lactate",
        "wbc", "bun", "inr", "ph", "paco2", "pao2", "fio2",
    ]
    rich_demo_cols = ["age", "gender"]

    # Read with flexible column selection (some columns may not exist)
    rich_df_raw = pd.read_csv(rich_csv, nrows=max_rows)
    available_rich_cols = [c for c in rich_base_cols + rich_lab_cols + rich_demo_cols if c in rich_df_raw.columns]
    rich_df = rich_df_raw[available_rich_cols].copy()
    del rich_df_raw

    # --- Read COCO CSV ---
    coco_base_cols = [
        "icustay_id", "hr", "hospital_expire_flag", "icu_los",
        "heartrate", "tempc", "glucose", "hemoglobin", "potassium",
        "sodium", "sysbp", "diasbp", "meanbp", "resprate", "spo2",
        "gender", "age", "ethnicity",
    ]
    coco_df_raw = pd.read_csv(coco_csv, nrows=max_rows)
    available_coco_cols = [c for c in coco_base_cols + rich_lab_cols if c in coco_df_raw.columns]
    coco_df = coco_df_raw[available_coco_cols].copy()
    del coco_df_raw

    # --- Per-stay aggregation (Step 1) ---
    rich_agg = _aggregate_per_stay(rich_df)
    coco_agg = _aggregate_per_stay(coco_df)

    # Merge extra first-24h features needed by severity/acuity and mortality LR.
    merge_cols = [
        c
        for c in ["gcs_total", "admission_type"] + rich_lab_cols + rich_demo_cols
        if c in rich_agg.columns and c not in coco_agg.columns
    ]
    if merge_cols and "icustay_id" in rich_agg.columns and "icustay_id" in coco_agg.columns:
        merge_df = rich_agg[["icustay_id"] + merge_cols].copy()
        coco_agg = coco_agg.merge(merge_df, on="icustay_id", how="left", suffixes=("", "_rich"))

    # ---- 1. Arrival rates by hour ----
    if "admit_hour" in rich_agg.columns:
        admit_hours = rich_agg["admit_hour"].dropna().astype(int)
        hour_counts = np.zeros(24, dtype=float)
        for h in admit_hours:
            hour_counts[int(h) % 24] += 1
        if hour_counts.sum() > 0:
            hour_counts = hour_counts / hour_counts.sum() * 24 * 2.0
        arrival_rates = hour_counts.tolist()
    else:
        arrival_rates = [2.0] * 24

    # ---- 2. Partial-SOFA severity ----
    coco_agg["severity"] = coco_agg.apply(_partial_sofa_severity, axis=1)
    sev_scores = coco_agg["severity"].values
    sev_scores = sev_scores[~np.isnan(sev_scores)]
    sev_scores = np.clip(sev_scores, 0.01, 0.99)

    sev_a, sev_b = 2.0, 5.0
    if beta_dist is not None and len(sev_scores) > 10:
        a_fit, b_fit, _, _ = beta_dist.fit(sev_scores, floc=0, fscale=1)
        sev_a, sev_b = float(a_fit), float(b_fit)

    # ---- 3. Acuity tiers ----
    if "gcs_total" in rich_agg.columns:
        rich_agg["severity_tmp"] = rich_agg.apply(_partial_sofa_severity, axis=1)
        gcs_vals = rich_agg["gcs_total"].fillna(np.nan)
        sev_vals = rich_agg["severity_tmp"].fillna(0.5)
        acuity_labels = [_acuity_from_sofa(s, g) for g, s in zip(gcs_vals, sev_vals)]
    else:
        coco_agg_sev = coco_agg["severity"].fillna(0.5)
        acuity_labels = [_acuity_from_sofa(s, np.nan) for s in coco_agg_sev]

    acuity_series = pd.Series(acuity_labels)
    acuity_counts = acuity_series.value_counts(normalize=True).to_dict()
    acuity_fracs = {
        "critical": float(acuity_counts.get("critical", 0.16)),
        "serious": float(acuity_counts.get("serious", 0.11)),
        "stable": float(acuity_counts.get("stable", 0.73)),
    }

    # ---- 4. Clinical phenotype classification (Step 3) ----
    coco_agg["phenotype"] = coco_agg.apply(_classify_phenotype, axis=1)
    pheno_counts = coco_agg["phenotype"].value_counts(normalize=True).to_dict()
    diag_proportions = {label: float(pheno_counts.get(label, 0.0)) for label in PHENOTYPE_LABELS}
    # Ensure sums to 1
    total_p = sum(diag_proportions.values())
    if total_p > 0:
        diag_proportions = {k: v / total_p for k, v in diag_proportions.items()}

    # ---- 5. LOS lognormal params — 5 buckets (Step 5) ----
    if "icu_los" in coco_agg.columns:
        coco_agg["los_hours"] = coco_agg["icu_los"] * 24.0
    else:
        coco_agg["los_hours"] = np.nan

    coco_agg["sev_bucket_5"] = coco_agg["severity"].apply(_severity_bucket_5)
    coco_agg["sev_bucket_3"] = coco_agg["severity"].apply(_severity_bucket)

    los_params_5: Dict[str, List[float]] = {}
    los_ks: Dict[str, float] = {}
    for bucket in ["very_low", "low", "medium", "high", "very_high"]:
        bucket_los = coco_agg.loc[coco_agg["sev_bucket_5"] == bucket, "los_hours"].dropna()
        bucket_los = bucket_los[bucket_los > 0].values
        mu, sigma, ks_p = _fit_los_bucket(bucket_los)
        los_params_5[bucket] = [mu, sigma]
        los_ks[bucket] = ks_p

    # Legacy 3-bucket params
    los_params_3: Dict[str, List[float]] = {}
    for bucket in ["low", "medium", "high"]:
        bucket_los = coco_agg.loc[coco_agg["sev_bucket_3"] == bucket, "los_hours"].dropna()
        bucket_los = bucket_los[bucket_los > 0].values
        mu, sigma, _ = _fit_los_bucket(bucket_los)
        los_params_3[bucket] = [mu, sigma]

    # ---- 6. Mortality rates (legacy bucket-based) ----
    coco_agg["expire"] = coco_agg["hospital_expire_flag"].fillna(0).astype(float)
    overall_mort = float(coco_agg["expire"].mean()) if len(coco_agg) > 0 else 0.116

    mort_by_sev: Dict[str, float] = {}
    for bucket in ["low", "medium", "high"]:
        bucket_df = coco_agg[coco_agg["sev_bucket_3"] == bucket]
        mort_by_sev[bucket] = float(bucket_df["expire"].mean()) if len(bucket_df) > 0 else overall_mort

    # Acuity-based mortality
    if "gcs_total" in coco_agg.columns:
        coco_agg["acuity"] = [
            _acuity_from_sofa(s, g)
            for s, g in zip(coco_agg["severity"], coco_agg["gcs_total"].fillna(np.nan))
        ]
    else:
        # Try merging GCS from rich data
        if "gcs_total" in rich_agg.columns:
            gcs_map = rich_agg[["icustay_id", "gcs_total"]].drop_duplicates(subset=["icustay_id"])
            merged = coco_agg.merge(gcs_map, on="icustay_id", how="left", suffixes=("", "_gcs"))
            gcs_col = "gcs_total_gcs" if "gcs_total_gcs" in merged.columns else "gcs_total"
            coco_agg["acuity"] = [
                _acuity_from_sofa(s, g)
                for s, g in zip(merged["severity"], merged[gcs_col].fillna(np.nan))
            ]
        else:
            coco_agg["acuity"] = coco_agg["severity"].apply(
                lambda s: "critical" if s >= 0.6 else ("serious" if s >= 0.3 else "stable")
            )

    mort_by_acuity: Dict[str, float] = {}
    for tier in ["critical", "serious", "stable"]:
        tier_df = coco_agg[coco_agg["acuity"] == tier]
        if len(tier_df) > 0:
            mort_by_acuity[tier] = float(tier_df["expire"].mean())
        else:
            defaults = {"critical": 0.25, "serious": 0.12, "stable": 0.05}
            mort_by_acuity[tier] = defaults[tier]

    # ---- 7. Mortality logistic regression (Step 4) ----
    lr_result = _fit_mortality_model(coco_agg, n_folds=5)

    # ---- 8. Demographics ----
    age_mean = 63.0
    age_std = 17.0
    male_frac = 0.56
    if "age" in rich_agg.columns:
        ages = rich_agg["age"].dropna()
        if len(ages) > 10:
            age_mean = float(ages.mean())
            age_std = float(max(1.0, ages.std()))
    if "gender" in rich_agg.columns:
        gender_counts = rich_agg["gender"].value_counts()
        total_g = gender_counts.sum()
        if total_g > 0:
            male_frac = float(gender_counts.get("M", 0)) / total_g

    n_patients = int(coco_agg["icustay_id"].nunique()) if "icustay_id" in coco_agg.columns else len(coco_agg)

    # ---- 9. Recommended resources per unit ----
    mean_arrival = float(np.mean(arrival_rates))
    bucket_weights = {"very_low": 0.20, "low": 0.30, "medium": 0.25, "high": 0.15, "very_high": 0.10}
    mean_los = 0.0
    los_rng = np.random.default_rng(42)
    for bucket, bw in bucket_weights.items():
        p = los_params_5.get(bucket, [3.0, 0.8])
        mu_l, sigma_l = p[0], p[1]
        raw_samples = los_rng.lognormal(mean=mu_l, sigma=sigma_l, size=4096)
        mean_los += bw * float(np.mean(np.minimum(raw_samples, 168.0)))
    n_units = 3
    target_occ = 0.75
    total_needed = mean_arrival * mean_los / target_occ
    rec_per_unit = max(2, int(math.ceil(total_needed / n_units)))

    profile = CalibratedProfile(
        arrival_rates_by_hour=arrival_rates,
        severity_beta_a=sev_a,
        severity_beta_b=sev_b,
        acuity_fractions=acuity_fracs,
        los_lognormal_params=los_params_3,
        mortality_by_acuity=mort_by_acuity,
        mortality_by_severity_bucket=mort_by_sev,
        overall_mortality_rate=overall_mort,
        diagnosis_proportions=diag_proportions,
        source_n_patients=n_patients,
        recommended_resources_per_unit=rec_per_unit,
        # v2 fields
        mortality_lr_coefficients=lr_result["coefficients"],
        mortality_lr_feature_names=lr_result["feature_names"],
        mortality_lr_scaler_mean=lr_result["scaler_mean"],
        mortality_lr_scaler_scale=lr_result["scaler_scale"],
        mortality_cv_auc=lr_result["cv_auc"],
        mortality_cv_brier=lr_result["cv_brier"],
        age_mean=age_mean,
        age_std=age_std,
        male_fraction=male_frac,
        los_lognormal_params_5=los_params_5,
        los_ks_pvalues=los_ks,
    )

    # Diagnostic plots
    if diagnostics_dir:
        _save_diagnostics(profile, coco_agg, diagnostics_dir)

    return profile


def _save_diagnostics(profile: CalibratedProfile, df: "pd.DataFrame", output_dir: str) -> None:
    """Save diagnostic plots to output_dir if visualization module available."""
    try:
        from .visualization import plot_los_empirical_vs_fitted, plot_los_qq
        d = Path(output_dir)
        d.mkdir(parents=True, exist_ok=True)

        # Collect empirical data per bucket
        empirical: Dict[str, np.ndarray] = {}
        for bucket in ["very_low", "low", "medium", "high", "very_high"]:
            bucket_los = df.loc[df["sev_bucket_5"] == bucket, "los_hours"].dropna()
            bucket_los = bucket_los[bucket_los > 0].values
            if len(bucket_los) > 0:
                empirical[bucket] = bucket_los

        if empirical:
            plot_los_empirical_vs_fitted(
                empirical, profile.los_lognormal_params_5,
                save_path=str(d / "los_empirical_vs_fitted.png"),
            )
            plot_los_qq(
                empirical, profile.los_lognormal_params_5,
                save_path=str(d / "los_qq.png"),
            )
    except Exception:
        pass


# ===================================================================
# Serialization
# ===================================================================

def save_profile(profile: CalibratedProfile, path: str) -> None:
    """Serialize CalibratedProfile to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(asdict(profile), f, indent=2)


def load_profile(path: str) -> CalibratedProfile:
    """Deserialize CalibratedProfile from JSON.

    Filters out unknown keys so old profiles with missing new fields
    load cleanly using defaults.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Filter to only known fields
    import dataclasses
    valid_fields = {f.name for f in dataclasses.fields(CalibratedProfile)}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return CalibratedProfile(**filtered)
