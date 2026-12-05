"""
Architecture reference:
  Harutyunyan et al. (2019) "Multitask learning and benchmarking with clinical
  time series data." Scientific Data 6, 96.

Data loading / management / result saving:
  Adapted from Benchmark_2_MIMIC_III.py
"""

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
from sklearn.model_selection import train_test_split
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


# =========================================
# Models — Architecture from Harutyunyan et al. (2019)
# =========================================


class StandardLSTMRegressor(nn.Module):
    """
    Standard LSTM for LOS regression (Harutyunyan et al., 2019 Section 3.1).

    Architecture:
      - One (or more) LSTM layer(s) over the full sequence.
      - Dropout applied on non-recurrent connections after LSTM output.
      - Fully-connected layer with ReLU activation at every timestep.
      - Deep supervision: during training, MSE is averaged over ALL timesteps
        (each timestep predicts the same LOS target).
      - Inference: prediction from the LAST timestep is returned.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        # Dropout on non-recurrent connections is handled by nn.LSTM when
        # num_layers > 1; we add an explicit Dropout after the LSTM output.
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            out: (batch, seq_len)  — LOS prediction at every timestep
        """
        H, _ = self.lstm(x)              # (batch, seq_len, hidden_size)
        H = self.dropout(H)
        out = self.relu(self.fc(H))      # (batch, seq_len, 1)
        return out.squeeze(-1)           # (batch, seq_len)


class ChannelwiseLSTMRegressor(nn.Module):
    """
    Channel-wise LSTM for LOS regression (Harutyunyan et al., 2019 Section 3.2).

    Architecture:
      - One *bidirectional* LSTM per input feature (channel), each processing
        that feature's 1-D time series independently.
      - All per-channel LSTM outputs are concatenated along the feature
        dimension at every timestep.
      - A shared (left-to-right) LSTM sits on top of the concatenated
        representation.
      - Dropout on non-recurrent connections after the shared LSTM.
      - Fully-connected layer with ReLU activation at every timestep.
      - Deep supervision and inference same as StandardLSTMRegressor.

    Note:
      The paper uses 17 clinical variable channels.  Here the number of
      channels equals the number of input features in the preprocessed CSV so
      that the module generalises to any dataset.
    """

    def __init__(
        self,
        n_features: int,
        channel_hidden: int = 8,
        shared_hidden: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.n_features = n_features

        # One bidirectional LSTM per feature channel
        self.channel_lstms = nn.ModuleList(
            [
                nn.LSTM(
                    input_size=1,
                    hidden_size=channel_hidden,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                )
                for _ in range(n_features)
            ]
        )

        # Shared LSTM: input size = n_features * channel_hidden * 2  (bidirectional)
        shared_input_size = n_features * channel_hidden * 2
        self.shared_lstm = nn.LSTM(
            input_size=shared_input_size,
            hidden_size=shared_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(shared_hidden, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)
        Returns:
            out: (batch, seq_len)  — LOS prediction at every timestep
        """
        channel_outs = []
        for i, lstm in enumerate(self.channel_lstms):
            x_i = x[:, :, i : i + 1]    # (batch, seq_len, 1)
            out, _ = lstm(x_i)           # (batch, seq_len, channel_hidden * 2)
            channel_outs.append(out)

        # Concatenate along feature dimension
        combined = torch.cat(channel_outs, dim=-1)  # (batch, seq_len, n_features * channel_hidden * 2)

        H, _ = self.shared_lstm(combined)   # (batch, seq_len, shared_hidden)
        H = self.dropout(H)
        out = self.relu(self.fc(H))          # (batch, seq_len, 1)
        return out.squeeze(-1)               # (batch, seq_len)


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
    """
    Train with deep supervision (Harutyunyan et al., 2019):
      - Model returns predictions at every timestep: shape (batch, seq_len).
      - The same LOS target is broadcast across all timesteps.
      - Loss = MSE averaged over all (batch × seq_len) elements.
    """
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
            y_pred_all = model(X_batch)                          # (batch, seq_len)
            seq_len = y_pred_all.size(1)

            # Deep supervision: broadcast single LOS target across all timesteps
            y_target = y_batch.unsqueeze(1).expand(-1, seq_len)  # (batch, seq_len)
            loss = criterion(y_pred_all, y_target)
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

                y_pred_all = model(X_batch)
                seq_len = y_pred_all.size(1)
                y_target = y_batch.unsqueeze(1).expand(-1, seq_len)
                loss = criterion(y_pred_all, y_target)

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


def get_predictions(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
):
    """
    Collect predictions on a DataLoader.
    The model outputs (batch, seq_len); the LAST timestep is used as the
    final prediction, consistent with the paper's inference scheme.
    """
    model.eval()
    all_y_true = []
    all_y_pred = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)

            y_pred_all = model(X_batch)        # (batch, seq_len)
            y_pred = y_pred_all[:, -1]         # last timestep: (batch,)

            all_y_true.append(y_batch.numpy())
            all_y_pred.append(y_pred.cpu().numpy())

    y_true = np.concatenate(all_y_true, axis=0)
    y_pred = np.concatenate(all_y_pred, axis=0)
    return y_true, y_pred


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
# Main with repeated hold-out
# ------------------------


def main():
    # Paths and configuration
    # data_csv_path = "data/mimic-iii/Regression/(9) df_mimic_iii_regression_model.csv"
    # data_csv_path = "data/eicu/(10) df_eicu_model_regression.csv"
    # data_csv_path = "data/mimic-iv/(14) df_mimic_iv_model_regression.csv"

    data_csv_path = "data/mimic-iii/Regression/(10) df_mimic_iii_regression_model_30_days.csv"

    result_root = "result/mimic-iii_30"
    sequence_length = 24
    batch_size = 256
    base_random_state = 42
    test_size = 0.25   # 25 % held-out test set
    n_runs = 10        # repeat 10 times to compute µ ± σ

    # Model hyper-parameters (from Harutyunyan et al., 2019)
    hidden_size = 256      # Standard LSTM hidden units
    num_layers = 1         # LSTM depth
    dropout = 0.3          # Dropout rate (non-recurrent connections)
    channel_hidden = 8     # Units per per-feature bidirectional LSTM
    shared_hidden = 256    # Shared LSTM hidden units (Channel-wise model)
    learning_rate = 1e-3   # Adam learning rate (paper: 10^-3, β=0.91)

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
        "architecture": "Harutyunyan et al. (2019)",
        "models": ["Standard_LSTM", "Channelwise_LSTM"],
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
        "channel_hidden": channel_hidden,
        "shared_hidden": shared_hidden,
        "learning_rate": learning_rate,
    }
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    try:
        print(f"Run directory: {run_dir}")
        print(f"Run name: {run_name}")
        print(f"Architecture: Harutyunyan et al. (2019)")
        print(f"  - Standard LSTM (hidden={hidden_size}, layers={num_layers}, dropout={dropout})")
        print(f"  - Channel-wise LSTM (channel_hidden={channel_hidden}, shared={shared_hidden}, dropout={dropout})")
        print(f"  - Deep supervision: MSE averaged over all {sequence_length} timesteps")

        # 1) Load and prepare data (once)
        X, y, feature_cols = load_and_prepare_data(
            data_csv_path, sequence_length=sequence_length
        )
        n_samples, seq_len, n_features = X.shape
        print(f"\nTotal samples available: {n_samples}")

        # 2) Define model builders
        model_builders = {
            "Standard_LSTM": lambda: StandardLSTMRegressor(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            ),
            "Channelwise_LSTM": lambda: ChannelwiseLSTMRegressor(
                n_features=n_features,
                channel_hidden=channel_hidden,
                shared_hidden=shared_hidden,
                dropout=dropout,
            ),
        }

        metrics_records = []  # store metrics for every run × model

        # 3) Repeated hold-out: n_runs rounds with different random seeds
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

            # 10 % of trainval used as validation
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
            val_dataset   = IcuLosDataset(X_val,   y_val)
            test_dataset  = IcuLosDataset(X_test,  y_test)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
            test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"\nUsing device: {device}")

            # 3.3 Train and evaluate each model in this run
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
                    learning_rate=learning_rate,
                )

                y_true, y_pred = get_predictions(trained_model, test_loader, device)

                metrics = compute_regression_metrics(y_true, y_pred)
                metrics["model"] = model_name
                metrics["run"] = run_idx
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
                    print(f"  R: {metrics['R']:.4f}")
                else:
                    print("  R: NaN")
                print(f"  R2:  {metrics['R2']:.4f}")
                print(f"  Explained variance: {metrics['explained_variance']:.4f}")

        # 4) Aggregate all runs → µ ± σ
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
