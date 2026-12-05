import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    explained_variance_score,
)
from sklearn.model_selection import train_test_split, KFold
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import traceback

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Fallback to pytz if zoneinfo is unavailable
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
# Dataset
# ------------------------


class IcuLosDataset(Dataset):
    """Custom Dataset for ICU LOS time-series."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        # X: (n_samples, seq_len, n_features)
        # y: (n_samples,)
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ------------------------
# Variable-level attention (per feature)
# ------------------------


# ------------------------
# Variable-level attention (time and input dependent)
# ------------------------

class VariableAttentionTimeDependent(nn.Module):
    """
    Time dependent attention at variable level, similar to Deng et al.
    For each time step t:
        scores_t = x_t W + b
        alpha_t = softmax(scores_t) over feature dimension
    Then new input is X_new = alpha ⊙ X.

    We also return a global attention summary over features
    by averaging alpha over time and batch.
    """

    def __init__(self, n_features: int):
        super().__init__()
        # Linear layer shared across time, maps feature vector to feature scores
        self.linear = nn.Linear(n_features, n_features, bias=True)

    def forward(self, x):
        """
        x: (batch, seq_len, n_features)

        Returns:
            x_weighted: (batch, seq_len, n_features)
            alpha_summary: (n_features,) averaged over time and batch
        """
        # Apply linear transform per time step
        # scores: (batch, seq_len, n_features)
        scores = self.linear(x)

        # Attention weights per time step, softmax over feature dimension
        alpha = torch.softmax(scores, dim=-1)  # (batch, seq_len, n_features)

        # Elementwise weight
        x_weighted = x * alpha

        # Global summary: average over time and batch
        # alpha_mean_batch_time: (n_features,)
        alpha_mean_batch_time = alpha.mean(dim=1).mean(dim=0)

        return x_weighted, alpha_mean_batch_time



# ------------------------
# Models
# ------------------------


class RNNRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__()
        self.var_attn = VariableAttentionTimeDependent(input_size)

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        x_weighted, alpha_summary = self.var_attn(x)
        H, _ = self.rnn(x_weighted)          # (batch, seq_len, hidden_size)
        last_state = H[:, -1, :]             # use last time step
        out = self.fc1(last_state)
        out = self.relu(out)
        out = self.fc2(out)                  # (batch, 1)
        return out.squeeze(-1), alpha_summary


class GRURegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__()
        self.var_attn = VariableAttentionTimeDependent(input_size)

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x_weighted, alpha_summary = self.var_attn(x)
        H, _ = self.gru(x_weighted)
        last_state = H[:, -1, :]
        out = self.fc1(last_state)
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze(-1), alpha_summary


class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__()
        self.var_attn = VariableAttentionTimeDependent(input_size)

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x_weighted, alpha_summary = self.var_attn(x)
        H, _ = self.lstm(x_weighted)
        last_state = H[:, -1, :]
        out = self.fc1(last_state)
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze(-1), alpha_summary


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
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    medae = median_absolute_error(y_true, y_pred)
    mape = compute_mape(y_true, y_pred)

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        r = np.nan
    else:
        r, _ = pearsonr(y_true, y_pred)

    r2 = r2_score(y_true, y_pred)
    evs = explained_variance_score(y_true, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MedAE": medae,
        "MAPE": mape,
        "R": r,
        "R2": r2,
        "explained_variance": evs,
    }


# ------------------------
# Training and evaluation
# ------------------------


def train_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 30,
    patience: int = 5,
    learning_rate: float = 1e-3,
):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    best_state_dict = None
    epochs_no_improve = 0

    model.to(device)

    print(f"\nTraining {model_name}...")
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        num_train_samples = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred, _ = model(X_batch)
            y_pred = y_pred.view(-1)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()

            batch_size = X_batch.size(0)
            train_loss_sum += loss.item() * batch_size
            num_train_samples += batch_size

        avg_train_loss = train_loss_sum / max(num_train_samples, 1)

        model.eval()
        val_loss_sum = 0.0
        num_val_samples = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                y_pred, _ = model(X_batch)
                y_pred = y_pred.view(-1)
                loss = criterion(y_pred, y_batch)

                batch_size = X_batch.size(0)
                val_loss_sum += loss.item() * batch_size
                num_val_samples += batch_size

        avg_val_loss = val_loss_sum / max(num_val_samples, 1)

        print(
            f"Epoch {epoch:02d} - Train Loss: {avg_train_loss:.4f} - "
            f"Val Loss: {avg_val_loss:.4f}"
        )

        if avg_val_loss < best_val_loss - 1e-6:
            best_val_loss = avg_val_loss
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"Early stopping {model_name} at epoch {epoch} "
                    f"(no improvement for {patience} epochs)."
                )
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        model.to(device)

    return model


def get_predictions_and_attention(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
):
    model.eval()
    all_y_true = []
    all_y_pred = []
    all_attn = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred, attn_weights = model(X_batch)
            y_pred = y_pred.view(-1).cpu().numpy()
            y_true = y_batch.cpu().numpy()

            all_y_true.append(y_true)
            all_y_pred.append(y_pred)

            # attn_weights is (n_features,)
            if attn_weights is not None:
                all_attn.append(attn_weights.cpu().numpy())

    y_true = np.concatenate(all_y_true, axis=0)
    y_pred = np.concatenate(all_y_pred, axis=0)

    var_attention_avg = None  # (n_features,)
    if all_attn:
        attn = np.stack(all_attn, axis=0)  # (n_batches, n_features)
        var_attention_avg = attn.mean(axis=0)

    return y_true, y_pred, var_attention_avg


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
    total_na = int(na_counts.sum())
    print(f"Total NaNs in feature columns before imputation: {total_na}")
    if total_na > 0:
        df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
        print("Filled NaNs in feature columns with column medians.")

    # Sort by icustay_id and hr
    df = df.sort_values(["icustay_id", "hr"])

    # Re-identify feature columns (in case)
    exclude_cols = {"icustay_id", "hr", "icu_los"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    grouped = df.groupby("icustay_id", sort=False)

    X_list = []
    y_list = []

    for icu_id, group in grouped:
        group = group.sort_values("hr")

        group_24 = group[group["hr"].between(0, sequence_length - 1)]
        # Ensure we have at least one row for each hour 0..23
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
    tz = ZoneInfo("Asia/Bangkok")
    now = datetime.now(tz)
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    os.makedirs(base_root, exist_ok=True)

    base_run_name = timestamp
    run_name = base_run_name
    counter = 1

    while os.path.exists(os.path.join(base_root, run_name)):
        run_name = f"{base_run_name}_{counter}"
        counter += 1

    run_dir = os.path.join(base_root, run_name)
    os.makedirs(run_dir, exist_ok=False)

    return run_dir, run_name


# ------------------------
# Main with 10-fold CV
# ------------------------

def main():
    # Paths and configuration

    # data_csv_path = "data/mimic-iii/Regression/(2) df_mimic_iii_regression_model.csv"
    data_csv_path = "data/eicu/(10) df_eicu_model_regression.csv"
    # data_csv_path = "data/mimic-iv/(14) df_mimic_iv_model_regression.csv"
    
    result_root = "result/eICU"
    sequence_length = 24
    batch_size = 256
    base_random_state = 42
    test_size = 0.25
    n_runs = 10

    # Create run directory and report tee
    run_dir, run_name = create_run_directory(result_root)
    report_path = os.path.join(run_dir, f"report_{run_name}.txt")
    tee = Tee(report_path)
    original_stdout = sys.stdout
    sys.stdout = tee

    # Save config to JSON file
    config = {
        "data_csv_path": data_csv_path,
        "result_root": result_root,
        "run_name": run_name,
        "sequence_length": sequence_length,
        "batch_size": batch_size,
        "base_random_state": base_random_state,
        "test_size": test_size,
        "n_runs": n_runs,
    }
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    try:
        print(f"Run directory: {run_dir}")
        print(f"Run name: {run_name}")

        X, y, feature_cols = load_and_prepare_data(
            data_csv_path, sequence_length=sequence_length
        )
        n_samples, seq_len, n_features = X.shape
        print(f"\nTotal samples available: {n_samples}")

        # 2) Define models to benchmark
        model_builders = {
            "RNN": lambda: RNNRegressor(input_size=n_features),
            "GRU": lambda: GRURegressor(input_size=n_features),
            "LSTM": lambda: LSTMRegressor(input_size=n_features),
        }

        metrics_records = []
        attention_summaries = {name: [] for name in model_builders.keys()}

        for run_idx in range(1, n_runs + 1):
            seed = base_random_state + run_idx
            print(f"\n===== Run {run_idx}/{n_runs} (random_state={seed}) =====")

            np.random.seed(seed)
            torch.manual_seed(seed)

            # 3.1 Hold-out split: train+val vs test
            X_trainval, X_test, y_trainval, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=seed,
                shuffle=True,
            )

            X_train, X_val, y_train, y_val = train_test_split(
                X_trainval,
                y_trainval,
                test_size=0.1,
                random_state=seed,
                shuffle=True,
            )

            print("\nData split:")
            print(f"  X_train shape : {X_train.shape}")
            print(f"  y_train shape : {y_train.shape}")
            print(f"  X_val shape   : {X_val.shape}")
            print(f"  y_val shape   : {y_val.shape}")
            print(f"  X_test shape  : {X_test.shape}")
            print(f"  y_test shape  : {y_test.shape}")

            # 3.2 Build datasets and dataloaders
            train_dataset = IcuLosDataset(X_train, y_train)
            val_dataset = IcuLosDataset(X_val, y_val)
            test_dataset = IcuLosDataset(X_test, y_test)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"\nUsing device: {device}")

            for model_name, builder in model_builders.items():
                print(f"\n---------- Run {run_idx} - Model {model_name} ----------")
                model = builder()

                trained_model = train_model(
                    model_name=model_name,
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    num_epochs=30,
                    patience=5,
                    learning_rate=1e-3,
                )

                y_true, y_pred, var_attn_avg = get_predictions_and_attention(
                    trained_model, test_loader, device
                )

                metrics = compute_regression_metrics(y_true, y_pred)
                metrics["model"] = model_name
                metrics["run"] = run_idx
                metrics_records.append(metrics)

                pred_df = pd.DataFrame(
                    {
                        "y_true": y_true,
                        "y_pred": y_pred,
                    }
                )
                pred_path = os.path.join(
                    run_dir,
                    f"predictions_{model_name.lower()}_run{run_idx}_{run_name}.csv",
                )
                pred_df.to_csv(pred_path, index=False)
                print(f"Saved predictions for {model_name} (run {run_idx}) to: {pred_path}")

                if var_attn_avg is not None:
                    attention_summaries[model_name].append(var_attn_avg)

                print(f"\nRegression results for {model_name} (run {run_idx}, test set):")
                print(f"  MAE:  {metrics['MAE']:.4f}")
                print(f"  MSE:  {metrics['MSE']:.4f}")
                print(f"  RMSE: {metrics['RMSE']:.4f}")
                print(f"  MedAE: {metrics['MedAE']:.4f}")
                if not np.isnan(metrics['MAPE']):
                    print(f"  MAPE: {metrics['MAPE']:.4f}")
                else:
                    print("  MAPE: NaN")
                if not np.isnan(metrics['R']):
                    print(f"  R: {metrics['R']:.4f}")
                else:
                    print("  R: NaN")
                print(f"  R2:  {metrics['R2']:.4f}")
                print(f"  Explained variance: {metrics['explained_variance']:.4f}")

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

        print("\n========== Hold-out (test=0.25) results over "
              f"{n_runs} runs (mean ± std) ==========")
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

        for model_name, attn_list in attention_summaries.items():
            if not attn_list:
                continue
            arr = np.stack(attn_list, axis=0)      # (n_runs, n_features)
            attn_mean = arr.mean(axis=0)
            attn_std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(attn_mean)

            attn_df = pd.DataFrame(
                {
                    "feature": feature_cols,
                    "attention_mean": attn_mean,
                    "attention_std": attn_std,
                }
            )
            attn_path = os.path.join(
                run_dir,
                f"variable_attention_{model_name.lower()}_{run_name}.csv",
            )
            attn_df.to_csv(attn_path, index=False)
            print(f"Saved variable attention summary for {model_name} to: {attn_path}")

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
