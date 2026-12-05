from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

__all__ = [
    "MissingnessProfile",
    "TimeSeriesBatch",
    "compute_missingness_profile",
    "load_csv",
    "prepare_timeseries",
    "subset_batch",
]


# Common column name candidates used across supported datasets
ID_CANDIDATES = [
    "subject_id",
    "stay_id",
    "patientunitstayid",
    "hadm_id",
    "patient_id",
]
TIME_CANDIDATES = [
    "time_idx",
    "hour",
    "charttime_idx",
    "offset_hours",
    "timepoint",
]
TARGET_COLUMN = "icu_los"


@dataclass
class TimeSeriesBatch:
    """Aligned time-series batch with optional static covariates.

    Shapes:
    - sequences: (n_samples, seq_len, n_features)
    - masks:     (n_samples, seq_len, n_features) — 1.0 where observed, 0.0 where missing
    - targets:   (n_samples,)
    - static_numeric:     (n_samples, n_static_numeric) or None
    - static_categorical: (n_samples, n_static_categorical) or None
    """

    sequences: np.ndarray
    masks: np.ndarray
    targets: np.ndarray
    feature_names: List[str]
    patient_ids: np.ndarray
    static_numeric: Optional[np.ndarray] = None
    static_numeric_names: Optional[List[str]] = None
    static_categorical: Optional[np.ndarray] = None
    static_categorical_names: Optional[List[str]] = None


@dataclass
class MissingnessProfile:
    """Missingness summary across features and timepoints."""

    overall: float
    per_feature: Dict[str, float]
    per_timepoint: Dict[str, float]


def _infer_column(columns: List[str], candidates: List[str], kind: str) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise KeyError(f"Unable to infer {kind} column. Checked candidates: {candidates}")


def _identify_static_columns(df: pd.DataFrame, id_col: str, feature_cols: List[str]) -> List[str]:
    """Return columns whose values do not vary within an ID group."""
    static_cols: List[str] = []
    if not feature_cols:
        return static_cols
    grouped = df.groupby(id_col)
    for col in feature_cols:
        # If every group has <= 1 unique (non-na) value, treat as static
        if grouped[col].nunique(dropna=True).max() <= 1:
            static_cols.append(col)
    return static_cols


def load_csv(path: Path | str) -> pd.DataFrame:
    """Load a cohort CSV and validate the presence of the target column.

    - Requires a column named `icu_los` as the regression target.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    df = pd.read_csv(p)
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Expected target column '{TARGET_COLUMN}' in dataset {p}")
    return df


def prepare_timeseries(df: pd.DataFrame) -> TimeSeriesBatch:
    """Convert a long-form cohort table into aligned sequences and masks.

    Expects one identifier column and one time index column (auto-inferred
    among common candidates). All other columns (except target) are treated
    as candidate features; those invariant within an ID become static.
    """
    columns = df.columns.tolist()
    id_col = _infer_column(columns, ID_CANDIDATES, "identifier")
    time_col = _infer_column(columns, TIME_CANDIDATES, "time index")

    feature_cols = [c for c in columns if c not in {id_col, time_col, TARGET_COLUMN}]
    sorted_df = df.sort_values([id_col, time_col]).reset_index(drop=True)

    # Split features into dynamic vs static, then further by dtype
    static_cols = _identify_static_columns(sorted_df, id_col, feature_cols)
    dynamic_cols = [c for c in feature_cols if c not in static_cols]

    # Dynamic features must be numeric for diffusion-based imputation
    dynamic_non_numeric = [c for c in dynamic_cols if not ptypes.is_numeric_dtype(sorted_df[c])]
    if dynamic_non_numeric:
        cols = ", ".join(dynamic_non_numeric)
        raise TypeError(
            "Dynamic features must be numeric. Convert categoricals before ingestion: "
            f"{cols}"
        )

    if dynamic_cols:
        # numeric_df = sorted_df[dynamic_cols].apply(pd.to_numeric, errors="coerce")
        numeric_df = (sorted_df[dynamic_cols].apply(pd.to_numeric, errors="coerce").astype(np.float32))
        sorted_df = sorted_df.assign(**{c: numeric_df[c] for c in dynamic_cols})

    # Establish canonical time index
    time_points = sorted_df[time_col].dropna().unique().tolist()
    seq_len = len(time_points)
    t_index = {value: idx for idx, value in enumerate(time_points)}

    groups = list(sorted_df.groupby(id_col))
    n_samples = len(groups)
    n_dyn = len(dynamic_cols)

    static_numeric_cols = [c for c in static_cols if ptypes.is_numeric_dtype(sorted_df[c])]
    static_categorical_cols = [c for c in static_cols if c not in static_numeric_cols]

    sequences = (
        np.full((n_samples, seq_len, n_dyn), np.nan, dtype=np.float32)
        if n_dyn
        else np.empty((n_samples, seq_len, 0), dtype=np.float32)
    )
    masks = (
        np.zeros((n_samples, seq_len, n_dyn), dtype=np.float32)
        if n_dyn
        else np.empty((n_samples, seq_len, 0), dtype=np.float32)
    )
    static_numeric = (
        np.full((n_samples, len(static_numeric_cols)), np.nan, dtype=np.float32)
        if static_numeric_cols
        else None
    )
    static_categorical = (
        np.empty((n_samples, len(static_categorical_cols)), dtype=object)
        if static_categorical_cols
        else None
    )
    targets = np.zeros(n_samples, dtype=np.float32)
    patient_ids = np.empty(n_samples, dtype=object)

    for i, (pid, g) in enumerate(groups):
        patient_ids[i] = pid
        target_values = g[TARGET_COLUMN].dropna().values
        targets[i] = target_values[0] if len(target_values) else np.nan

        if static_numeric is not None:
            static_numeric[i] = (
            #     g[static_numeric_cols].iloc[0].astype(float).to_numpy(dtype=np.float32)
            # )
                g[static_numeric_cols].iloc[0].astype(np.float32).to_numpy(dtype=np.float32)
            )
        if static_categorical is not None:
            static_categorical[i] = (
                g[static_categorical_cols].iloc[0].astype(str).to_numpy(dtype=object)
            )

        if n_dyn == 0:
            continue
        for _, row in g.iterrows():
            t_val = row[time_col]
            if pd.isna(t_val) or t_val not in t_index:
                continue
            t = t_index[t_val]
            values = row[dynamic_cols].to_numpy(dtype=np.float32, copy=True)
            obs = ~np.isnan(values)
            sequences[i, t, obs] = values[obs]
            masks[i, t, obs] = 1.0

    return TimeSeriesBatch(
        sequences=sequences,
        masks=masks,
        targets=targets,
        feature_names=dynamic_cols,
        patient_ids=patient_ids,
        static_numeric=static_numeric,
        static_numeric_names=static_numeric_cols or None,
        static_categorical=static_categorical,
        static_categorical_names=static_categorical_cols or None,
    )


def subset_batch(batch: TimeSeriesBatch, indices: np.ndarray) -> TimeSeriesBatch:
    """Select a subset of samples from a batch by index array."""
    return TimeSeriesBatch(
        sequences=batch.sequences[indices],
        masks=batch.masks[indices],
        targets=batch.targets[indices],
        feature_names=list(batch.feature_names),
        patient_ids=batch.patient_ids[indices],
        static_numeric=None if batch.static_numeric is None else batch.static_numeric[indices],
        static_numeric_names=None if batch.static_numeric_names is None else list(batch.static_numeric_names),
        static_categorical=None if batch.static_categorical is None else batch.static_categorical[indices],
        static_categorical_names=None if batch.static_categorical_names is None else list(batch.static_categorical_names),
    )


def compute_missingness_profile(batch: TimeSeriesBatch) -> MissingnessProfile:
    """Compute overall, per-feature, and per-timepoint missing fractions."""
    total = batch.sequences.size
    missing = int(np.isnan(batch.sequences).sum())
    overall = float(missing / total) if total else 0.0

    per_feature: Dict[str, float] = {}
    for j, name in enumerate(batch.feature_names):
        vals = batch.sequences[:, :, j]
        per_feature[name] = float(np.isnan(vals).sum() / vals.size) if vals.size else 0.0

    per_timepoint: Dict[str, float] = {}
    seq_len = batch.sequences.shape[1] if batch.sequences.ndim == 3 else 0
    for t in range(seq_len):
        vals = batch.sequences[:, t, :]
        per_timepoint[f"t{t:02d}"] = float(np.isnan(vals).sum() / vals.size) if vals.size else 0.0

    return MissingnessProfile(overall=overall, per_feature=per_feature, per_timepoint=per_timepoint)
