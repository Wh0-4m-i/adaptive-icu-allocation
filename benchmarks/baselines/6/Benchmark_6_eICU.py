"""
Architecture reference:
  Ling et al. "Machine Learning Prediction of ICU Mortality and Length of Stay
  in Atrial Fibrillation: A MIMIC-IV/MIMIC-III Study."

Models for LOS regression (Section 2.4 of paper):
  Primary   : LightGBM            (best external-validation performance)
  Baselines : Gradient Boosting, Linear Regression, Random Forest, KNN, MLP

Preprocessing (Section 2.3 of paper):
  - First-24-hour time series aggregated to static features (min, max, mean, std
    per variable) to match the paper's "first 24-hour predictors" paradigm.
  - Median imputation fitted on training data only (scikit-learn Pipeline).
  - StandardScaler normalisation fitted on training data only.

Training / evaluation (Section 2.5):
  - Repeated hold-out (n_runs = 10) with different random seeds.
  - preprocessing pipeline is fitted inside each run on the training fold
    only, preventing information leakage.

Data loading / management / result saving:
  Adapted from Benchmark_2_MIMIC_III.py (unchanged).
"""

import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import traceback

try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False

try:
    from zoneinfo import ZoneInfo
except ImportError:
    import pytz

    class ZoneInfo:
        def __init__(self, name: str):
            self.tz = pytz.timezone(name)

        def __getattr__(self, item):
            return getattr(self.tz, item)


# ------------------------
# Utility: Tee for logging
# ------------------------


class Tee:
    """Simple tee to write stdout to both console and a file."""

    def __init__(self, filepath: str, mode: str = "w"):
        self.file = open(filepath, mode, encoding="utf-8")
        self._stdout = sys.stdout

    def write(self, data):
        self._stdout.write(data)
        self.file.write(data)

    def flush(self):
        self._stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


# ------------------------
# Feature engineering
# ------------------------


def aggregate_timeseries_features(X: np.ndarray) -> np.ndarray:
    """
    Aggregate a time-series array into static (per-stay) features.

    The paper uses first-24-hour aggregate statistics (minimum, maximum,
    mean, etc.) as predictors.  We compute mean, min, max, and std for
    every feature over the time dimension.

    Args:
        X : (n_samples, seq_len, n_features)

    Returns:
        X_static : (n_samples, n_features * 4)
                   [means | mins | maxs | stds] concatenated
    """
    means = X.mean(axis=1)          # (n_samples, n_features)
    mins  = X.min(axis=1)
    maxs  = X.max(axis=1)
    stds  = X.std(axis=1)
    return np.concatenate([means, mins, maxs, stds], axis=1)


def make_agg_feature_names(feature_cols: list[str]) -> list[str]:
    """Return column names for the aggregated feature matrix."""
    names = []
    for stat in ("mean", "min", "max", "std"):
        names.extend(f"{c}__{stat}" for c in feature_cols)
    return names


# ------------------------
# Sklearn pipeline builder
# ------------------------


def build_pipeline(estimator) -> Pipeline:
    """
    Preprocessing pipeline from Section 2.3 of the paper:
      1. Median imputation  (fitted on training data only)
      2. StandardScaler     (fitted on training data only)
      3. Regression estimator
    """
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("model",   estimator),
        ]
    )


# ------------------------
# Model definitions
# ------------------------


def get_model_definitions() -> dict:
    """
    Return the six regression models used in Ling et al.
    Parameters follow the paper's pragmatic strategy:
    'default or minimally adjusted parameters'.
    """
    models = {
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42,
        ),
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        "KNN": KNeighborsRegressor(
            n_neighbors=5,
            n_jobs=-1,
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(100, 50),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        ),
    }

    if _LGBM_AVAILABLE:
        models["LightGBM"] = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        print(
            "[WARNING] lightgbm is not installed. "
            "LightGBM model will be skipped. "
            "Install with: pip install lightgbm"
        )

    return models


# ------------------------
# Metrics
# ------------------------


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    if not np.any(mask):
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    medae = median_absolute_error(y_true, y_pred)
    mape  = compute_mape(y_true, y_pred)

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        r = np.nan
    else:
        r, _ = pearsonr(y_true, y_pred)

    r2  = r2_score(y_true, y_pred)
    evs = explained_variance_score(y_true, y_pred)

    return {
        "MAE":               mae,
        "MSE":               mse,
        "RMSE":              rmse,
        "MedAE":             medae,
        "MAPE":              mape,
        "R":                 r,
        "R2":                r2,
        "explained_variance": evs,
    }


# ------------------------
# Data loading and preprocessing
# ------------------------


def load_and_prepare_data(csv_path: str, sequence_length: int = 24):
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Drop rows with missing icu_los
    df = df.dropna(subset=["icu_los"])

    # Identify feature columns
    exclude_cols = {"icustay_id", "hr", "icu_los"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # Replace infinity with NaN
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

    # Check NaN in features
    na_counts = df[feature_cols].isna().sum()
    total_na  = int(na_counts.sum())
    print(f"Total NaNs in feature columns before imputation: {total_na}")
    # if total_na > 0:
    #     df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    #     print("Filled NaNs in feature columns with column medians.")

    # Sort by icustay_id and hr
    df = df.sort_values(["icustay_id", "hr"])

    # Re-identify feature columns (in case)
    exclude_cols = {"icustay_id", "hr", "icu_los"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    grouped = df.groupby("icustay_id", sort=False)

    X_list = []
    y_list = []

    for icu_id, group in grouped:
        group    = group.sort_values("hr")
        group_24 = group[group["hr"].between(0, sequence_length - 1)]

        if group_24["hr"].nunique() < sequence_length:
            continue

        group_24 = (
            group_24.drop_duplicates(subset="hr")
            .set_index("hr")
            .sort_index()
        )

        if group_24.shape[0] < sequence_length:
            continue

        group_24 = group_24.iloc[:sequence_length]

        X_list.append(group_24[feature_cols].values)
        y_list.append(group_24["icu_los"].iloc[0])

    print(f"Number of ICU stays with full 0..{sequence_length - 1} hours: {len(X_list)}")
    if len(X_list) == 0:
        raise ValueError(
            "No ICU stays with complete 0..23 hour coverage. "
            "Check hr values and sequence_length, or your preprocessing."
        )

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.float32)

    n_samples, seq_len, n_features = X.shape
    print(f"\nData prepared:")
    print(f"  Number of ICU stays (n_samples): {n_samples}")
    print(f"  Number of time steps (sequence_length): {seq_len}")
    print(f"  Number of features (n_features): {n_features}")
    print(
        f"  LOS target statistics: "
        f"min={y.min():.3f}, max={y.max():.3f}, "
        f"mean={y.mean():.3f}, median={np.median(y):.3f}"
    )

    return X, y, feature_cols


# ------------------------
# Run directory utilities
# ------------------------


def create_run_directory(base_root: str):
    tz  = ZoneInfo("Asia/Bangkok")
    now = datetime.now(tz)
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    os.makedirs(base_root, exist_ok=True)

    base_run_name = timestamp
    run_name = base_run_name
    counter  = 1

    while os.path.exists(os.path.join(base_root, run_name)):
        run_name = f"{base_run_name}_{counter}"
        counter += 1

    run_dir = os.path.join(base_root, run_name)
    os.makedirs(run_dir, exist_ok=False)

    return run_dir, run_name


# ------------------------
# Main with repeated hold-out
# ------------------------


def main():
    # Paths and configuration
    # data_csv_path = "data/mimic-iii/Regression/(9) df_mimic_iii_regression_model.csv"
    data_csv_path = "data/eicu/(10) df_eicu_model_regression.csv"
    # data_csv_path = "data/mimic-iv/(14) df_mimic_iv_model_regression.csv"

    result_root        = "result/mimic-eicu"
    sequence_length    = 24
    base_random_state  = 42
    test_size          = 0.25   # 25 % held-out test set
    n_runs             = 10     # repeat 10 times to compute µ ± σ

    # Create run directory and tee logger
    run_dir, run_name = create_run_directory(result_root)
    report_path = os.path.join(run_dir, f"report_{run_name}.txt")
    tee = Tee(report_path)
    original_stdout = sys.stdout
    sys.stdout = tee

    # Save config
    config = {
        "data_csv_path":    data_csv_path,
        "result_root":      result_root,
        "run_name":         run_name,
        "sequence_length":  sequence_length,
        "base_random_state": base_random_state,
        "test_size":        test_size,
        "n_runs":           n_runs,
        "architecture":     "Ling et al. — static ML (LightGBM, GradientBoosting, "
                            "LinearRegression, RandomForest, KNN, MLP)",
        "feature_aggregation": "mean, min, max, std per feature over 24 h",
        "preprocessing":    "median imputation + StandardScaler (fit on train only)",
    }
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    try:
        print(f"Run directory: {run_dir}")
        print(f"Run name:      {run_name}")
        print(f"Architecture:  Ling et al. — static ML models")
        print(f"  Models       : LightGBM, GradientBoosting, LinearRegression, "
              f"RandomForest, KNN, MLP")
        print(f"  Features     : mean / min / max / std of each channel over 24 h")
        print(f"  Preprocessing: median imputation + StandardScaler (per-fold)")

        # 1) Load time-series data (same pipeline as Benchmark_2)
        X, y, feature_cols = load_and_prepare_data(
            data_csv_path, sequence_length=sequence_length
        )
        n_samples, seq_len, n_features = X.shape
        print(f"\nTotal samples available: {n_samples}")

        # 2) Aggregate time series → static feature matrix (once; split later)
        #    Shape: (n_samples, n_features * 4)
        X_static    = aggregate_timeseries_features(X)
        agg_cols    = make_agg_feature_names(feature_cols)
        print(f"Aggregated static feature shape: {X_static.shape}  "
              f"({n_features} features × 4 statistics)")

        # 3) Define base model objects (cloned fresh for every run)
        model_definitions = get_model_definitions()

        metrics_records = []  # one dict per (run, model)

        # 4) Repeated hold-out: n_runs rounds with different random seeds
        for run_idx in range(1, n_runs + 1):
            seed = base_random_state + run_idx
            print(f"\n===== Run {run_idx}/{n_runs} (random_state={seed}) =====")

            np.random.seed(seed)

            # Hold-out split: 75 % train, 25 % test
            X_train, X_test, y_train, y_test = train_test_split(
                X_static,
                y,
                test_size=test_size,
                random_state=seed,
                shuffle=True,
            )

            print("\nData split:")
            print(f"  X_train shape : {X_train.shape}")
            print(f"  y_train shape : {y_train.shape}")
            print(f"  X_test shape  : {X_test.shape}")
            print(f"  y_test shape  : {y_test.shape}")

            # 5) Train and evaluate each model
            for model_name, base_estimator in model_definitions.items():
                print(f"\n---------- Run {run_idx} - Model {model_name} ----------")

                # Clone + wrap in fresh preprocessing pipeline (prevents leakage)
                pipeline = build_pipeline(clone(base_estimator))

                print(f"Fitting {model_name}...")
                pipeline.fit(X_train, y_train)

                y_pred = pipeline.predict(X_test)
                y_true = y_test

                metrics = compute_regression_metrics(y_true, y_pred)
                metrics["model"] = model_name
                metrics["run"]   = run_idx
                metrics_records.append(metrics)

                # Save raw predictions for this run
                pred_df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
                pred_path = os.path.join(
                    run_dir,
                    f"predictions_{model_name.lower()}_run{run_idx}_{run_name}.csv",
                )
                pred_df.to_csv(pred_path, index=False)
                print(f"Saved predictions for {model_name} (run {run_idx}) to: {pred_path}")

                # Pretty-print metrics for this run
                print(f"\nRegression results for {model_name} (run {run_idx}, test set):")
                print(f"  MAE:  {metrics['MAE']:.4f}")
                print(f"  MSE:  {metrics['MSE']:.4f}")
                print(f"  RMSE: {metrics['RMSE']:.4f}")
                print(f"  MedAE: {metrics['MedAE']:.4f}")
                if not np.isnan(metrics["MAPE"]):
                    print(f"  MAPE: {metrics['MAPE']:.4f}")
                else:
                    print("  MAPE: NaN")
                if not np.isnan(metrics["R"]):
                    print(f"  R:    {metrics['R']:.4f}")
                else:
                    print("  R: NaN")
                print(f"  R2:   {metrics['R2']:.4f}")
                print(f"  Explained variance: {metrics['explained_variance']:.4f}")

        # 6) Aggregate all runs → µ ± σ
        results_df = pd.DataFrame(metrics_records)
        metrics_path = os.path.join(
            run_dir, f"los_ts_benchmark_holdout_per_run_{run_name}.csv"
        )
        results_df.to_csv(metrics_path, index=False)
        print(f"\nSaved per-run metrics to: {metrics_path}")

        metrics_cols = [
            "MAE",
            "MSE",
            "RMSE",
            "MedAE",
            "MAPE",
            "R",
            "R2",
            "explained_variance",
        ]

        mean_df = (
            results_df.groupby("model")[metrics_cols]
            .mean()
            .rename(columns=lambda c: c + "_mean")
        )
        std_df = (
            results_df.groupby("model")[metrics_cols]
            .std(ddof=1)
            .rename(columns=lambda c: c + "_std")
        )
        summary_df = pd.concat([mean_df, std_df], axis=1).reset_index()

        print(
            f"\n========== Hold-out (test={test_size}) results over "
            f"{n_runs} runs (mean ± std) =========="
        )
        for _, row in summary_df.iterrows():
            print(f"\nModel: {row['model']}")
            for m in metrics_cols:
                mu = row[m + "_mean"]
                sd = row[m + "_std"]
                if np.isnan(mu) or np.isnan(sd):
                    print(f"  {m}: NaN")
                else:
                    print(f"  {m}: {mu:.4f} ± {sd:.4f}")

        summary_path = os.path.join(
            run_dir, f"los_ts_benchmark_holdout_summary_{run_name}.csv"
        )
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSaved mean ± std summary metrics to: {summary_path}")

        print(f"\nAll results saved under: {run_dir}")

    except Exception as e:
        error_path = os.path.join(run_dir, f"error_{run_name}.txt")
        with open(error_path, "w", encoding="utf-8") as f:
            f.write("ERROR OCCURRED:\n")
            f.write(repr(e))
            f.write("\n\nFull traceback:\n")
            f.write(traceback.format_exc())
        print("\nException occurred, see error file for details.")
        print(traceback.format_exc())
    finally:
        sys.stdout = original_stdout
        tee.close()


if __name__ == "__main__":
    main()
