import json
import os
import sys
import io
import math
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    explained_variance_score,
)
from xgboost import XGBRegressor

try:
    from scipy.stats import pearsonr
except ImportError:
    pearsonr = None

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

try:
    import pytz
except ImportError:
    pytz = None


class StdoutTee:
    """Context manager that tees stdout to console and an in-memory buffer."""

    def __init__(self):
        self.buffer = io.StringIO()
        self._original_stdout = sys.stdout

    def write(self, data):
        self._original_stdout.write(data)
        self.buffer.write(data)

    def flush(self):
        self._original_stdout.flush()
        self.buffer.flush()

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self._original_stdout


def get_bangkok_now():
    """Return current time in Asia/Bangkok timezone."""
    if ZoneInfo is not None:
        return datetime.now(ZoneInfo("Asia/Bangkok"))
    if pytz is not None:
        tz = pytz.timezone("Asia/Bangkok")
        return datetime.now(tz)
    return datetime.utcnow()


def create_unique_run_dir(base_root):
    """Create a unique timestamped run directory under base_root."""
    now_bangkok = get_bangkok_now()
    timestamp = now_bangkok.strftime("%Y%m%d_%H%M%S")
    base_name = timestamp
    run_name = base_name
    os.makedirs(base_root, exist_ok=True)
    counter = 1
    while os.path.exists(os.path.join(base_root, run_name)):
        run_name = f"{base_name}_{counter}"
        counter += 1
    run_dir = os.path.join(base_root, run_name)
    os.makedirs(run_dir, exist_ok=False)
    return run_dir, run_name


def compute_mape(y_true, y_pred):
    """Compute MAPE (%) with masking of zero targets."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    non_zero_mask = y_true_arr != 0
    if not np.any(non_zero_mask):
        return float("nan")
    rel_errors = np.abs(
        (y_true_arr[non_zero_mask] - y_pred_arr[non_zero_mask]) / y_true_arr[non_zero_mask]
    )
    return float(np.mean(rel_errors) * 100.0)


def compute_pearson_r(y_true, y_pred):
    """Compute Pearson correlation coefficient using scipy or numpy."""
    y_true_arr = np.asarray(y_true, dtype=float).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=float).ravel()
    if y_true_arr.size < 2:
        return float("nan")
    if pearsonr is not None:
        r_val, _ = pearsonr(y_true_arr, y_pred_arr)
        return float(r_val)
    corr_matrix = np.corrcoef(y_true_arr, y_pred_arr)
    return float(corr_matrix[0, 1])


def compute_metrics(y_true, y_pred):
    """Compute all required regression metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true_arr, y_pred_arr)
    mse = mean_squared_error(y_true_arr, y_pred_arr)
    rmse = math.sqrt(mse)
    medae = median_absolute_error(y_true_arr, y_pred_arr)
    mape = compute_mape(y_true_arr, y_pred_arr)
    r_value = compute_pearson_r(y_true_arr, y_pred_arr)
    r2 = r2_score(y_true_arr, y_pred_arr)
    evs = explained_variance_score(y_true_arr, y_pred_arr)
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MedAE": medae,
        "MAPE": mape,
        "R": r_value,
        "R2": r2,
        "explained_variance": evs,
    }


def build_preprocessor(X_train_raw: pd.DataFrame):
    """Build ColumnTransformer with imputation + OneHotEncoder."""
    numeric_columns = X_train_raw.select_dtypes(
        include=[np.number, "bool"]
    ).columns.tolist()
    categorical_columns = X_train_raw.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    # numeric: median imputation
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    # categorical: most_frequent imputation + OneHot
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # for older sklearn
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", ohe),
        ]
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_columns),
            ("cat", categorical_transformer, categorical_columns),
        ]
    )
    return preprocess


def build_models():
    """Build regression models similar to the paper."""
    models = {
        "linear": (
            "LinearRegression",
            LinearRegression(),
        ),
        "svr": (
            "SVR (RBF kernel)",
            Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    ("svr", SVR(kernel="rbf")),
                ]
            ),
        ),
        "rf": (
            "RandomForestRegressor",
            RandomForestRegressor(
                random_state=42,
                n_jobs=-1,
            ),
        ),
        "xgb": (
            "XGBRegressor",
            XGBRegressor(
                random_state=42,
                objective="reg:squarederror",
                verbosity=0,
            ),
        ),
    }
    return models


def aggregate_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    ...
    df = df[df["hr"].between(0, 23)]
    df = df.dropna(subset=["icu_los"])
    df["icu_los"] = df["icu_los"].astype(float)

    agg_dict = {
        "icu_los": "first",
        "gender": "first",
        "age": "first",
        "ethnicity": "first",

        "heartrate": "mean",
        "tempc": "mean",
        "glucose": "mean",
        "hemoglobin": "mean",
        "potassium": "mean",
        "sodium": "mean",
        "sysbp": "mean",
        "diasbp": "mean",
        "meanbp": "mean",
        "resprate": "mean",
        "spo2": "mean",
    }

    grouped = df.groupby("icustay_id", as_index=False).agg(agg_dict)
    return grouped


def main():
    csv_path = "data/mimic-iii/Regression/(2) df_mimic_iii_regression_model.csv"
    # csv_path = "data/eicu/data/eicu/(10) df_eicu_model_regression.csv"
    # csv_path = "data/mimic-iv/(14) df_mimic_iv_model_regression.csv"
    
    base_root = "result/mimic-iii"
    n_repeats = 10
    test_size = 0.25
    max_svr_samples = None  # limit SVR training size to keep runtime reasonable

    with StdoutTee() as tee:
        # Create unique run directory first
        run_dir, run_name = create_unique_run_dir(base_root)

        print(f"Run name: {run_name}")
        print(f"Run directory: {run_dir}")
        print(f"Source CSV: {csv_path}")

        # Save config to JSON file
        config = {
            "csv_path": csv_path,
            "base_root": base_root,
            "run_name": run_name,
            "n_repeats": n_repeats,
            "test_size": test_size,
            "max_svr_samples": max_svr_samples,
        }
        config_path = os.path.join(run_dir, "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

        # ---------------------------------------------------------------------
        # 1) Load and aggregate dataset to 24-hour summary per icustay_id
        # ---------------------------------------------------------------------
        df_full = pd.read_csv(csv_path)
        total_rows_raw = len(df_full)
        unique_icustay_raw = df_full["icustay_id"].nunique() if "icustay_id" in df_full.columns else None

        print("\nRaw dataset information")
        print(f"  Total rows in CSV: {total_rows_raw}")
        if unique_icustay_raw is not None:
            print(f"  Unique icustay_id (raw): {unique_icustay_raw}")

        # aggregate 0-23 hr timeseries to per-stay features
        df_agg = aggregate_timeseries(df_full)
        total_rows_agg = len(df_agg)
        print("\nAggregated dataset (per icustay_id, full icu_los range)")
        print(f"  Rows (icustay_id) after aggregation: {total_rows_agg}")

        # target and features
        y_full = df_agg["icu_los"].astype(float)
        # drop icu_los (target) and icustay_id (identifier) from features
        X_raw = df_agg.drop(columns=["icu_los", "icustay_id"])

        # LOS statistics after cleaning
        icu_los_min = float(y_full.min())
        icu_los_max = float(y_full.max())
        icu_los_mean = float(y_full.mean())
        icu_los_median = float(y_full.median())
        icu_los_std = float(y_full.std())

        print("\nicu_los statistics after removing missing values")
        print(f"    Min:    {icu_los_min:.4f}")
        print(f"    Max:    {icu_los_max:.4f}")
        print(f"    Mean:   {icu_los_mean:.4f}")
        print(f"    Median: {icu_los_median:.4f}")
        print(f"    Std:    {icu_los_std:.4f}")

        # ---------------------------------------------------------------------
        # 2) Repeated train-test splits and model training
        # ---------------------------------------------------------------------
        metrics_records = []  # per run, per model
        predictions_saved = False  # save predictions only once to keep file count manageable

        random_states = list(range(n_repeats))

        for run_idx, rs in enumerate(random_states):
            print(f"\n========== Repeat {run_idx + 1} / {n_repeats} (random_state={rs}) ==========")

            X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                X_raw,
                y_full,
                test_size=test_size,
                random_state=rs,
                shuffle=True,
            )

            # Build and fit ColumnTransformer on training data only
            preprocess = build_preprocessor(X_train_raw)
            preprocess.fit(X_train_raw)

            # Transform train and test sets
            X_train = preprocess.transform(X_train_raw)
            X_test = preprocess.transform(X_test_raw)

            print("Transformed data shapes")
            print(f"  X_train shape: {X_train.shape}")
            print(f"  y_train shape: {y_train.shape}")
            print(f"  X_test shape:  {X_test.shape}")
            print(f"  y_test shape:  {y_test.shape}")

            models = build_models()


            for model_key, (model_name, model) in models.items():
                print(f"\nTraining model: {model_name}")
            
                X_train_fit = X_train
                y_train_fit = y_train
            
                if (
                    model_key == "svr"
                    and (max_svr_samples is not None)
                    and X_train.shape[0] > max_svr_samples
                ):
                    rng = np.random.RandomState(rs)
                    idx = rng.choice(X_train.shape[0], size=max_svr_samples, replace=False)
                    X_train_fit = X_train[idx]
                    y_train_fit = y_train.iloc[idx]
                    print(
                        f"  SVR training data subsampled to {max_svr_samples} examples "
                        f"from {X_train.shape[0]}"
                    )
            
                # fit model
                model.fit(X_train_fit, y_train_fit)
                y_pred = model.predict(X_test)

                metrics_dict = compute_metrics(y_test, y_pred)

                record = {
                    "run_idx": run_idx,
                    "random_state": rs,
                    "model": model_name,
                }
                record.update(metrics_dict)
                metrics_records.append(record)

                print(f"Results for {model_name} (run {run_idx + 1}):")
                print(f"  MAE:                {metrics_dict['MAE']: .6f}")
                print(f"  MSE:                {metrics_dict['MSE']: .6f}")
                print(f"  RMSE:               {metrics_dict['RMSE']: .6f}")
                print(f"  MedAE:              {metrics_dict['MedAE']: .6f}")
                if math.isnan(metrics_dict["MAPE"]):
                    mape_str = "nan"
                else:
                    mape_str = f"{metrics_dict['MAPE']: .6f}"
                print(f"  MAPE (%):           {mape_str}")
                if math.isnan(metrics_dict["R"]):
                    r_str = "nan"
                else:
                    r_str = f"{metrics_dict['R']: .6f}"
                print(f"  Pearson R:          {r_str}")
                print(f"  R2:                 {metrics_dict['R2']: .6f}")
                print(f"  Explained variance: {metrics_dict['explained_variance']: .6f}")

                # save predictions for run 0 only, to avoid too many files
                if not predictions_saved:
                    # ensure index alignment
                    if isinstance(y_test, pd.Series):
                        index_vals = y_test.index.to_numpy()
                        y_true_vals = y_test.to_numpy(dtype=float)
                    else:
                        index_vals = np.arange(len(y_test))
                        y_true_vals = np.asarray(y_test, dtype=float)

                    y_pred_vals = np.asarray(y_pred, dtype=float)

                    predictions_df = pd.DataFrame(
                        {
                            "index": index_vals,
                            "y_true": y_true_vals,
                            "y_pred": y_pred_vals,
                        }
                    )
                    pred_csv_path = os.path.join(
                        run_dir, f"predictions_{model_key}_{run_name}.csv"
                    )
                    predictions_df.to_csv(pred_csv_path, index=False)
                    print(f"  Saved predictions CSV (first repeat only): {pred_csv_path}")

            predictions_saved = True

        # ---------------------------------------------------------------------
        # 3) Aggregate results across repeats: mean ± std per model
        # ---------------------------------------------------------------------
        metrics_df = pd.DataFrame(metrics_records)

        # save raw per-run metrics
        per_run_csv = os.path.join(run_dir, f"los_regression_per_run_{run_name}.csv")
        metrics_df.to_csv(per_run_csv, index=False)
        print(f"\nPer-run metrics CSV: {per_run_csv}")

        # compute mean and std for each model and metric
        agg = metrics_df.groupby("model").agg(
            {
                "MAE": ["mean", "std"],
                "MSE": ["mean", "std"],
                "RMSE": ["mean", "std"],
                "MedAE": ["mean", "std"],
                "MAPE": ["mean", "std"],
                "R": ["mean", "std"],
                "R2": ["mean", "std"],
                "explained_variance": ["mean", "std"],
            }
        )

        # flatten columns
        agg.columns = [f"{metric}_{stat}" for metric, stat in agg.columns]
        agg = agg.reset_index()

        summary_csv_path = os.path.join(run_dir, f"los_regression_summary_{run_name}.csv")
        agg.to_csv(summary_csv_path, index=False)

        print("\nSummary of regression performance across repeats (mean ± std):")
        for _, row in agg.iterrows():
            model_name = row["model"]
            print(f"\nModel: {model_name}")
            for metric in [
                "MAE",
                "MSE",
                "RMSE",
                "MedAE",
                "MAPE",
                "R",
                "R2",
                "explained_variance",
            ]:
                mean_val = row[f"{metric}_mean"]
                std_val = row[f"{metric}_std"]
                if math.isnan(mean_val):
                    mean_str = "nan"
                else:
                    mean_str = f"{mean_val:.4f}"
                if math.isnan(std_val):
                    std_str = "nan"
                else:
                    std_str = f"{std_val:.4f}"
                print(f"  {metric}: {mean_str} ± {std_str}")

        print(f"\nResults saved to directory: {run_dir}")
        print(f"Summary CSV: {summary_csv_path}")

        # Save complete text report of all printed output
        report_path = os.path.join(run_dir, f"report_{run_name}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(tee.buffer.getvalue())
        print(f"Report TXT: {report_path}")


if __name__ == "__main__":
    main()
