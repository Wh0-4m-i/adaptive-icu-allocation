from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

############################################################################################################################
# Explain

# Function & Dataclass

# Functions
############################################################################################################################

ID_CANDIDATES = [
    "subject_id",
    "icustay_id",
    "stay_id",
    "patientunitstayid",
    "hadm_id",
    "patient_id",
]
TIME_CANDIDATES = [
    "hr",
    "time_idx",
    "hour",
    "charttime_idx",
    "offset_hours",
    "timepoint",
]
TARGET_COLUMN = "icu_los"


@dataclass
class TimeSeriesBatch:
    sequences: np.ndarray  # shape: (n_samples, seq_len, n_features)
    masks: np.ndarray  # shape: (n_samples, seq_len, n_features)
    targets: np.ndarray  # shape: (n_samples,)
    feature_names: List[str]
    patient_ids: np.ndarray
    static_numeric: Optional[np.ndarray] = None  # shape: (n_samples, n_static_numeric)
    static_numeric_names: Optional[List[str]] = None
    static_categorical: Optional[np.ndarray] = None  # shape: (n_samples, n_static_categorical)
    static_categorical_names: Optional[List[str]] = None


@dataclass
class MissingnessProfile:
    overall: float
    per_feature: Dict[str, float]
    per_timepoint: Dict[str, float]


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Expected target column '{TARGET_COLUMN}' in dataset {path}")
    return df


def infer_column(columns: List[str], candidates: List[str], kind: str) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise KeyError(f"Unable to infer {kind} column. Checked: {candidates}")


def _identify_static_columns(df: pd.DataFrame, id_col: str, feature_cols: List[str]) -> List[str]:
    static_cols: List[str] = []
    if not feature_cols:
        return static_cols

    grouped = df.groupby(id_col)
    for col in feature_cols:
        unique_counts = grouped[col].nunique(dropna=True)
        if unique_counts.max() <= 1:
            static_cols.append(col)
    return static_cols


def prepare_timeseries(df: pd.DataFrame) -> TimeSeriesBatch:
    columns = df.columns.tolist()
    id_col = infer_column(columns, ID_CANDIDATES, "identifier")
    time_col = infer_column(columns, TIME_CANDIDATES, "time index")

    feature_cols = [c for c in columns if c not in {id_col, time_col, TARGET_COLUMN}]
    sorted_df = df.sort_values([id_col, time_col]).reset_index(drop=True)

    static_cols = _identify_static_columns(sorted_df, id_col, feature_cols)
    dynamic_cols = [c for c in feature_cols if c not in static_cols]

    dynamic_non_numeric = [c for c in dynamic_cols if not ptypes.is_numeric_dtype(sorted_df[c])]
    if dynamic_non_numeric:
        cols = ", ".join(dynamic_non_numeric)
        raise TypeError(
            "Dynamic features must be numeric for diffusion-based imputation. "
            f"Please convert categorical columns to numeric encodings before ingestion: {cols}"
        )

    # numeric_df = sorted_df[dynamic_cols].apply(pd.to_numeric, errors="coerce") if dynamic_cols else pd.DataFrame(index=sorted_df.index)
    numeric_df = (sorted_df[dynamic_cols].apply(pd.to_numeric, errors="coerce").astype(np.float32) if dynamic_cols else pd.DataFrame(index=sorted_df.index, dtype=np.float32))
    sorted_df = sorted_df.assign(**{c: numeric_df[c] for c in dynamic_cols}) if dynamic_cols else sorted_df

    time_points = sorted_df[time_col].dropna().unique().tolist()
    seq_len = len(time_points)
    time_mapping = {value: idx for idx, value in enumerate(time_points)}

    patient_groups = list(sorted_df.groupby(id_col))
    n_samples = len(patient_groups)
    feature_count = len(dynamic_cols)

    static_numeric_cols = [c for c in static_cols if ptypes.is_numeric_dtype(sorted_df[c])]
    static_categorical_cols = [c for c in static_cols if c not in static_numeric_cols]

    sequences = np.full((n_samples, seq_len, feature_count), np.nan, dtype=np.float32) if feature_count else np.empty((n_samples, seq_len, 0), dtype=np.float32)
    masks = np.zeros((n_samples, seq_len, feature_count), dtype=np.float32) if feature_count else np.empty((n_samples, seq_len, 0), dtype=np.float32)
    static_numeric = np.full((n_samples, len(static_numeric_cols)), np.nan, dtype=np.float32) if static_numeric_cols else None
    static_categorical = np.empty((n_samples, len(static_categorical_cols)), dtype=object) if static_categorical_cols else None
    targets = np.zeros(n_samples, dtype=np.float32)
    patient_ids = np.empty(n_samples, dtype=object)

    for i, (patient_id, group) in enumerate(patient_groups):
        patient_ids[i] = patient_id
        target_values = group[TARGET_COLUMN].dropna().values
        targets[i] = target_values[0] if len(target_values) else np.nan

        if static_numeric is not None:
            # static_numeric[i] = group[static_numeric_cols].iloc[0].astype(float).to_numpy(dtype=np.float32)
            static_numeric[i] = group[static_numeric_cols].iloc[0].astype(np.float32).to_numpy(dtype=np.float32)
        if static_categorical is not None:
            static_categorical[i] = group[static_categorical_cols].iloc[0].astype(str).to_numpy(dtype=object)

        if feature_count == 0:
            continue

        for _, row in group.iterrows():
            t_value = row[time_col]
            if pd.isna(t_value) or t_value not in time_mapping:
                continue
            t_idx = time_mapping[t_value]
            values = row[dynamic_cols].to_numpy(dtype=np.float32, copy=True)
            mask = ~np.isnan(values)
            sequences[i, t_idx, mask] = values[mask]
            masks[i, t_idx, mask] = 1.0

    return TimeSeriesBatch(
        sequences=sequences,
        masks=masks,
        targets=targets,
        feature_names=dynamic_cols,
        patient_ids=patient_ids,
        static_numeric=static_numeric,
        static_numeric_names=static_numeric_cols if static_numeric_cols else None,
        static_categorical=static_categorical,
        static_categorical_names=static_categorical_cols if static_categorical_cols else None,
    )


def subset_batch(batch: TimeSeriesBatch, indices: np.ndarray) -> TimeSeriesBatch:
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
    total_elements = batch.sequences.size
    missing = np.isnan(batch.sequences).sum()
    overall = float(missing / total_elements) if total_elements else 0.0

    per_feature: Dict[str, float] = {}
    for idx, feature in enumerate(batch.feature_names):
        feature_values = batch.sequences[:, :, idx]
        per_feature[feature] = float(np.isnan(feature_values).sum() / feature_values.size) if feature_values.size else 0.0

    per_timepoint: Dict[str, float] = {}
    seq_len = batch.sequences.shape[1] if batch.sequences.ndim == 3 else 0
    for t in range(seq_len):
        values = batch.sequences[:, t, :]
        per_timepoint[f"t{t:02d}"] = float(np.isnan(values).sum() / values.size) if values.size else 0.0

    return MissingnessProfile(overall=overall, per_feature=per_feature, per_timepoint=per_timepoint)
