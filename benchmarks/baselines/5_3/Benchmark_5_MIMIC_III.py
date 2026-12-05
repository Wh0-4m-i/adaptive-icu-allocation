import sys
import subprocess

subprocess.check_call([sys.executable, "-m", "pip", "install", "PyWavelets"])

import os
import json
import math
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import pywt
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Configuration
# ============================================================
CSV_PATH = "data/mimic-iii/Regression/(9) df_mimic_iii_regression_model.csv"
DB_NAME = "mimic_iii"
ROOT_OUT = "results"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join(ROOT_OUT, DB_NAME, TIMESTAMP)

SEED = 42
N_RUNS = 3
BATCH_SIZE = 16
MAX_EPOCHS = 100
PATIENCE = 12
LEARNING_RATE = 1e-3  # paper tuned unusually high LR, but this is safer for practical PyTorch training
WEIGHT_DECAY = 1e-5
HIDDEN_SIZE = 64
NUM_LAYERS = 1
DROPOUT = 0.0
NUM_WORKERS = 0

# Paper-aligned core choices
WAVELET = "db2"
DWT_LEVEL = 2
SEQ_LEN = 24
TARGET_COL_CANDIDATES = ["icu_los", "los", "los_days", "icu_los_days"]
ID_COL_CANDIDATES = ["icustay_id", "stay_id", "patientunitstayid", "hadm_id"]
TIME_COL_CANDIDATES = ["hr", "hour", "chart_hour", "hours_from_admit"]
FEATURE_CANDIDATES = {
    "heartrate": ["heartrate", "heart_rate", "hr_value"],
    "resprate": ["resprate", "respiratoryrate", "resp_rate"],
    "spo2": ["spo2", "sao2", "o2sat", "oxygensaturation"],
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Utilities
# ============================================================
def pick_first_existing(columns: List[str], candidates: List[str]) -> str:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"None of these columns were found: {candidates}")


def resolve_columns(df: pd.DataFrame) -> Dict[str, str]:
    cols = df.columns.tolist()
    resolved = {
        "id": pick_first_existing(cols, ID_COL_CANDIDATES),
        "time": pick_first_existing(cols, TIME_COL_CANDIDATES),
        "target": pick_first_existing(cols, TARGET_COL_CANDIDATES),
        "heartrate": pick_first_existing(cols, FEATURE_CANDIDATES["heartrate"]),
        "resprate": pick_first_existing(cols, FEATURE_CANDIDATES["resprate"]),
        "spo2": pick_first_existing(cols, FEATURE_CANDIDATES["spo2"]),
    }
    return resolved


def make_output_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


# ============================================================
# Data preparation
# ============================================================
def load_and_prepare_dataframe(csv_path: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    df = pd.read_csv(csv_path)
    cols = resolve_columns(df)

    use_cols = [cols["id"], cols["time"], cols["target"], cols["heartrate"], cols["resprate"], cols["spo2"]]
    df = df[use_cols].copy()
    df = df.sort_values([cols["id"], cols["time"]]).reset_index(drop=True)

    # Keep only rows where target is available. No clipping anywhere.
    df = df.dropna(subset=[cols["target"]]).copy()

    # Fill missing dynamic features within each stay, still no clipping.
    feat_cols = [cols["heartrate"], cols["resprate"], cols["spo2"]]
    df[feat_cols] = (
        df.groupby(cols["id"], sort=False)[feat_cols]
        .transform(lambda g: g.ffill().bfill())
    )

    # Per the paper, use only the 3 real-time vital signs.
    return df, cols


class SequenceBuilder:
    def __init__(self, df: pd.DataFrame, cols: Dict[str, str], seq_len: int = 24):
        self.df = df
        self.cols = cols
        self.seq_len = seq_len

    def build(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        id_col = self.cols["id"]
        time_col = self.cols["time"]
        target_col = self.cols["target"]
        feat_cols = [self.cols["heartrate"], self.cols["resprate"], self.cols["spo2"]]

        X_list, y_list, ids = [], [], []

        grouped = self.df.groupby(id_col, sort=False)
        for stay_id, g in grouped:
            g = g.sort_values(time_col).copy()

            # Use the first SEQ_LEN hours if available, otherwise pad with the patient's own last observation.
            # This mimics the paper's fixed input windows without clipping LOS or feature values.
            arr = g[feat_cols].to_numpy(dtype=np.float32)
            target = float(g[target_col].iloc[0])

            if len(arr) == 0:
                continue

            if len(arr) >= self.seq_len:
                seq = arr[: self.seq_len]
            else:
                pad_len = self.seq_len - len(arr)
                pad_block = np.repeat(arr[-1:, :], repeats=pad_len, axis=0)
                seq = np.concatenate([arr, pad_block], axis=0)

            X_list.append(seq)
            y_list.append(target)
            ids.append(stay_id)

        X = np.stack(X_list).astype(np.float32)
        y = np.array(y_list, dtype=np.float32)
        ids = np.array(ids)
        return X, y, ids


def stratified_split(ids: np.ndarray, y: np.ndarray, seed: int = 42):
    # 70 / 10 / 20 split on patient/stay level
    n_bins = min(10, max(2, len(np.unique(y)) // 50 if len(np.unique(y)) > 50 else 5))
    try:
        y_bins = pd.qcut(y, q=n_bins, duplicates="drop")
    except Exception:
        y_bins = pd.cut(y, bins=n_bins)

    idx = np.arange(len(ids))
    train_idx, temp_idx = train_test_split(
        idx,
        test_size=0.30,
        random_state=seed,
        stratify=y_bins,
    )

    y_temp = y[temp_idx]
    try:
        y_temp_bins = pd.qcut(y_temp, q=min(5, len(np.unique(y_temp))), duplicates="drop")
    except Exception:
        y_temp_bins = pd.cut(y_temp, bins=min(5, max(2, len(y_temp) // 100)))

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=2/3,
        random_state=seed,
        stratify=y_temp_bins,
    )
    return train_idx, val_idx, test_idx


def fit_feature_scaler(X_train: np.ndarray) -> Tuple[StandardScaler, np.ndarray]:
    train_2d = X_train.reshape(-1, X_train.shape[-1]).copy()
    train_feature_medians = np.nanmedian(train_2d, axis=0)
    inds = np.where(np.isnan(train_2d))
    if len(inds[0]) > 0:
        train_2d[inds] = np.take(train_feature_medians, inds[1])

    scaler = StandardScaler()
    scaler.fit(train_2d)
    return scaler, train_feature_medians


def transform_features(X: np.ndarray, scaler: StandardScaler, feature_medians: np.ndarray) -> np.ndarray:
    shp = X.shape
    X2 = X.reshape(-1, shp[-1]).copy()
    inds = np.where(np.isnan(X2))
    if len(inds[0]) > 0:
        X2[inds] = np.take(feature_medians, inds[1])
    X2 = scaler.transform(X2).reshape(shp)
    return X2.astype(np.float32)


# ============================================================
# Wavelet transform and dataset
# ============================================================
def dwt_lowpass_level2_1d(x: np.ndarray, wavelet: str = "db4", level: int = 2) -> np.ndarray:
    # Paper idea: low-pass twice, use approximation coefficients, then upsample back to original length.
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level, mode="symmetric")
    approx_only = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
    recon = pywt.waverec(approx_only, wavelet=wavelet, mode="symmetric")
    recon = recon[: len(x)]
    return recon.astype(np.float32)


def apply_wavelet_batch(X: np.ndarray, wavelet: str = "db4", level: int = 2) -> np.ndarray:
    X_w = np.empty_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        for j in range(X.shape[2]):
            X_w[i, :, j] = dwt_lowpass_level2_1d(X[i, :, j], wavelet=wavelet, level=level)
    return X_w


class LOSDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# ============================================================
# Model
# ============================================================
class WTLSTM(nn.Module):
    """
    Paper-faithful high-level architecture:
    DWT denoising -> unidirectional LSTM -> linear regression head.

    Notes:
    - No clipping of features or targets.
    - DWT is applied as preprocessing before LSTM, matching the paper description.
    - Final prediction uses the last hidden state of a unidirectional LSTM.
    """

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]
        pred = self.head(last_hidden).squeeze(-1)
        return pred


# ============================================================
# Training and evaluation
# ============================================================
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def safe_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def evaluate(model: nn.Module, loader: DataLoader, criterion, device: str):
    model.eval()
    losses = []
    y_true_all, y_pred_all = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            losses.append(loss.item())
            y_true_all.append(yb.cpu().numpy())
            y_pred_all.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    mse_value = float(mean_squared_error(y_true, y_pred))
    metrics = {
        "mse": mse_value,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "madae": float(median_absolute_error(y_true, y_pred)),
        "r": safe_pearson_r(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
        "loss_mse": float(np.mean(losses)),
    }
    return metrics, y_true, y_pred


def train_model(model, train_loader, val_loader, device, max_epochs=100, patience=12, lr=1e-3):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    best_val = math.inf
    best_state = None
    history = []
    patience_ctr = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses)) if train_losses else math.nan
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        val_loss = val_metrics["loss_mse"]

        history.append({
            "epoch": epoch,
            "train_mse": train_loss,
            "val_mse": val_metrics["mse"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_madae": val_metrics["madae"],
            "val_r": val_metrics["r"],
            "val_r2": val_metrics["r2"],
        })

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ============================================================
# Multi-run helpers and main
# ============================================================
def summarize_runs(run_metrics_list, split_name: str):
    metric_names = ["mae", "mse", "rmse", "madae", "r", "r2"]
    summary = {}
    for name in metric_names:
        values = [float(run[split_name][name]) for run in run_metrics_list]
        mean_value = float(np.nanmean(values))
        std_value = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
        summary[name] = {
            "values": values,
            "mean": mean_value,
            "std": std_value,
            "mean_pm_std": f"{mean_value:.4f} ± {std_value:.4f}",
        }
    return summary


def run_once(run_id: int, base_df: pd.DataFrame, cols: Dict[str, str]):
    run_seed = SEED + run_id
    set_seed(run_seed)

    builder = SequenceBuilder(base_df, cols, seq_len=SEQ_LEN)
    X_raw, y, ids = builder.build()

    train_idx, val_idx, test_idx = stratified_split(ids, y, seed=run_seed)

    X_train_raw, y_train = X_raw[train_idx], y[train_idx]
    X_val_raw, y_val = X_raw[val_idx], y[val_idx]
    X_test_raw, y_test = X_raw[test_idx], y[test_idx]

    scaler, feature_medians = fit_feature_scaler(X_train_raw)
    X_train_scaled = transform_features(X_train_raw, scaler, feature_medians)
    X_val_scaled = transform_features(X_val_raw, scaler, feature_medians)
    X_test_scaled = transform_features(X_test_raw, scaler, feature_medians)

    X_train = apply_wavelet_batch(X_train_scaled, wavelet=WAVELET, level=DWT_LEVEL)
    X_val = apply_wavelet_batch(X_val_scaled, wavelet=WAVELET, level=DWT_LEVEL)
    X_test = apply_wavelet_batch(X_test_scaled, wavelet=WAVELET, level=DWT_LEVEL)

    train_ds = LOSDataset(X_train, y_train)
    val_ds = LOSDataset(X_val, y_val)
    test_ds = LOSDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = WTLSTM(
        input_size=3,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    model, history = train_model(
        model,
        train_loader,
        val_loader,
        device=DEVICE,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        lr=LEARNING_RATE,
    )

    criterion = nn.MSELoss()
    train_metrics, y_train_true, y_train_pred = evaluate(model, train_loader, criterion, DEVICE)
    val_metrics, y_val_true, y_val_pred = evaluate(model, val_loader, criterion, DEVICE)
    test_metrics, y_test_true, y_test_pred = evaluate(model, test_loader, criterion, DEVICE)

    run_dir = os.path.join(OUT_DIR, f"run_{run_id + 1}")
    make_output_dir(run_dir)

    torch.save(model.state_dict(), os.path.join(run_dir, "wt_lstm_model.pt"))
    pd.DataFrame(history).to_csv(os.path.join(run_dir, "training_history.csv"), index=False)
    pd.DataFrame({"y_true": y_test_true, "y_pred": y_test_pred}).to_csv(
        os.path.join(run_dir, "test_predictions.csv"), index=False
    )
    pd.DataFrame({"y_true": y_val_true, "y_pred": y_val_pred}).to_csv(
        os.path.join(run_dir, "val_predictions.csv"), index=False
    )
    pd.DataFrame({"y_true": y_train_true, "y_pred": y_train_pred}).to_csv(
        os.path.join(run_dir, "train_predictions.csv"), index=False
    )

    scaler_payload = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "feature_order": [cols["heartrate"], cols["resprate"], cols["spo2"]],
        "feature_medians": feature_medians.tolist(),
    }
    with open(os.path.join(run_dir, "feature_scaler.json"), "w", encoding="utf-8") as f:
        json.dump(scaler_payload, f, indent=2)

    run_payload = {
        "run_id": run_id + 1,
        "seed": run_seed,
        "sizes": {
            "n_total": int(len(y)),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
        },
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(run_payload, f, indent=2)

    return run_payload


def main():
    make_output_dir(OUT_DIR)

    df, cols = load_and_prepare_dataframe(CSV_PATH)
    all_runs = []
    for run_id in range(N_RUNS):
        print(f"Starting run {run_id + 1}/{N_RUNS}...")
        run_payload = run_once(run_id, df, cols)
        all_runs.append(run_payload)

    aggregate = {
        "config": {
            "csv_path": CSV_PATH,
            "db_name": DB_NAME,
            "output_dir": OUT_DIR,
            "base_seed": SEED,
            "n_runs": N_RUNS,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "wavelet": WAVELET,
            "dwt_level": DWT_LEVEL,
            "seq_len": SEQ_LEN,
            "device": DEVICE,
            "split": {"train": 0.70, "val": 0.10, "test": 0.20},
            "resolved_columns": cols,
            "no_clipping": True,
            "reported_metrics": ["mae", "mse", "rmse", "madae", "r", "r2"],
        },
        "runs": all_runs,
        "summary": {
            "train": summarize_runs(all_runs, "train"),
            "val": summarize_runs(all_runs, "val"),
            "test": summarize_runs(all_runs, "test"),
        },
    }

    with open(os.path.join(OUT_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    summary_rows = []
    for split_name in ["train", "val", "test"]:
        for metric_name in ["mae", "mse", "rmse", "madae", "r", "r2"]:
            item = aggregate["summary"][split_name][metric_name]
            summary_rows.append({
                "split": split_name,
                "metric": metric_name,
                "mean": item["mean"],
                "std": item["std"],
                "mean_pm_std": item["mean_pm_std"],
            })
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "metrics_summary_table.csv"), index=False)

    print(json.dumps(aggregate["summary"], indent=2))
    print(f"Saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
