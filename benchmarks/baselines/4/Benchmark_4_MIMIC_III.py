#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Benchmark_5: Kim et al. style transformer for ICU LOS on MIMIC-III

- uses every feature in the file (except the target LOS column)
- uses all LOS values (no clipping)
- train/test split with test_size = 0.25
- 10 repeated runs, summarised as mean +/- SD
- results are written to results/benchmarks

Backbone follows the idea in:
  Kim et al., "Transformer-based model for predicting length of stay
  in intensive care unit in sepsis patients", Frontiers in Medicine, 2025.

Taken directly from the paper:
  - input batch normalization before the fzCLSBlock
  - trainable, zero-initialised CLS token
  - multi-head self-attention with 5 heads
  - two-layer FFN in the encoder block
  - skip-connected token (global CLS + local feature-wise tokens)

Note: the paper does not state d_model / FFN dimension,
so standard values are used (d_model=80, FFN=320); this is an approximation.
"""

import json
import os
import sys
from datetime import datetime
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

try:
    from scipy.stats import pearsonr
except ImportError:
    pearsonr = None

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ------------------------------
# ------------------------------

DATA_PATH = "data/mimic-iii/Regression/(2) df_mimic_iii_regression_model.csv"
# DATA_PATH = "data/mimic-iv/(14) df_mimic_iv_model_regression.csv"
# DATA_PATH = "data/eicu/(10) df_eicu_model_regression.csv"

OUT_BASE_DIR = "results/benchmarks"

N_RUNS = 10
TEST_SIZE = 0.25
BASE_RANDOM_STATE = 42

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 30          # runtime friendly
STEP_SIZE = 10
LR_GAMMA = 0.96

TARGET_COL_FALLBACK = "los_icu"

D_MODEL = 80
N_HEAD = 5
NUM_LAYERS = 1
FFN_DIM = 320           # 4 * D_MODEL, standard transformer FFN size
DROPOUT = 0.1


# ------------------------------
# ------------------------------

def get_bangkok_now() -> datetime:
    """Return the current datetime in the Asia/Bangkok timezone."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Bangkok"))
    except Exception:
        try:
            import pytz
            tz = pytz.timezone("Asia/Bangkok")
            return datetime.now(tz)
        except Exception:
            return datetime.now()


def make_timestamp_bangkok() -> str:
    return get_bangkok_now().strftime("%Y%m%d_%H%M%S")


# ------------------------------
# ------------------------------

class SepsisLikeTransformerRegressor(nn.Module):
    """
    Approximation of the model in Kim et al.:

    - per-feature input batch normalization before the fzCLSBlock
    - fzCLSBlock: concatenate BN(x) with a trainable CLS token
    - dense (shared linear) embedding for feature-wise tokens
    - one TransformerEncoder (AttnEncoderBlock) layer, 5-head self-attention
    - standard two-layer FFN in the encoder
    - skip-connected token: global CLS + local feature-wise token through a dense layer
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = D_MODEL,
        nhead: int = N_HEAD,
        num_layers: int = NUM_LAYERS,
        dim_feedforward: int = FFN_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model

        self.input_bn = nn.BatchNorm1d(num_features)

        # shape: scalar (1) -> d_model
        self.feature_proj = nn.Linear(1, d_model)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layernorm = nn.LayerNorm(d_model)

        self.local_dense = nn.Linear(num_features * d_model, d_model)

        # output head (global+local token -> scalar LOS)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, num_features]
        """
        b, f = x.shape
        assert f == self.num_features, "num_features does not match the input"

        x = self.input_bn(x)

        # 2) feature-wise dense embedding
        #    [b, f] -> [b, f, 1] -> [b, f, d_model]
        x = x.view(b, f, 1)
        feat_emb = self.feature_proj(x)

        # 3) CLS token: [1,1,d_model] -> [b,1,d_model]
        cls = self.cls_token.expand(b, 1, self.d_model)

        # 4) concat CLS + feature tokens: [b, f+1, d_model]
        z = torch.cat([cls, feat_emb], dim=1)

        # 5) Transformer encoder (AttnEncoderBlock)
        z = self.encoder(z)
        z = self.layernorm(z)

        cls_out = z[:, 0, :]          # [b, d_model]
        feature_tokens = z[:, 1:, :]  # [b, f, d_model]

        # 7) local dense (flatten feature-wise tokens)
        local = self.local_dense(feature_tokens.reshape(b, -1))  # [b, d_model]

        # 8) skip-connected token: global + local
        combined = cls_out + local

        # 9) output layer
        y_hat = self.out(combined).squeeze(-1)  # [b]

        return y_hat


# ------------------------------
# Data helper
# ------------------------------

def detect_target_column(df: pd.DataFrame) -> str:
    """
    Guess the target column as the column whose name contains 'los'.
    If none is found, use TARGET_COL_FALLBACK.
    """
    los_candidates = [c for c in df.columns if "los" in c.lower()]
    if len(los_candidates) == 0:
        print(
            f"[WARN] no column name contains 'los'; using TARGET_COL_FALLBACK = '{TARGET_COL_FALLBACK}'",
            file=sys.stderr,
        )
        if TARGET_COL_FALLBACK not in df.columns:
            raise ValueError(
                "target column not found (auto-detect and fallback both failed)"
            )
        return TARGET_COL_FALLBACK
    if len(los_candidates) > 1:
        print(
            f"[INFO] several candidate LOS columns found; using the first: {los_candidates}",
            file=sys.stderr,
        )
    print(f"[INFO] using target column = '{los_candidates[0]}'", file=sys.stderr)
    return los_candidates[0]


def load_data(path: str) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Load the data, clear inf/-inf, and drop NaN rows in target and features
    so that no NaN reaches the model.
    """
    df = pd.read_csv(path)
    print(f"[INFO] data loaded: shape = {df.shape}", file=sys.stderr)

    target_col = detect_target_column(df)

    df = df.replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df[~df[target_col].isna()].copy()
    after = len(df)
    if after < before:
        print(
            f"[WARN] dropped {before - after} rows with NaN {target_col} ({after} left)",
            file=sys.stderr,
        )

    feature_cols = [c for c in df.columns if c != target_col]

    before_feat = len(df)
    df = df.dropna(subset=feature_cols)
    after_feat = len(df)
    if after_feat < before_feat:
        print(
            f"[WARN] dropped {before_feat - after_feat} rows with NaN features ({after_feat} left)",
            file=sys.stderr,
        )

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float32)

    print(f"[INFO] number of features = {X.shape[1]}", file=sys.stderr)
    print(f"[INFO] total samples = {X.shape[0]}", file=sys.stderr)

    if np.isnan(X).any() or np.isnan(y).any():
        nX = int(np.isnan(X).sum())
        ny = int(np.isnan(y).sum())
        raise ValueError(f"[FATAL] NaN found in X ({nX}) or y ({ny}) after dropna()")

    return X, y, target_col


# ------------------------------
# Training / Evaluation
# ------------------------------

def train_one_run(
    X: np.ndarray,
    y: np.ndarray,
    run_idx: int,
    random_state: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Run one round of train/test split + train + evaluate.
    """
    print(f"\n[RUN {run_idx}] random_state = {random_state}", file=sys.stderr)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=random_state,
        shuffle=True,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    if np.isnan(X_train_scaled).any() or np.isnan(X_test_scaled).any():
        n_tr = int(np.isnan(X_train_scaled).sum())
        n_te = int(np.isnan(X_test_scaled).sum())
        raise ValueError(f"[FATAL] NaN after StandardScaler: train {n_tr}, test {n_te}")

    x_train_t = torch.from_numpy(X_train_scaled)
    y_train_t = torch.from_numpy(y_train)
    x_test_t = torch.from_numpy(X_test_scaled)
    y_test_t = torch.from_numpy(y_test)

    train_dataset = TensorDataset(x_train_t, y_train_t)
    test_dataset = TensorDataset(x_test_t, y_test_t)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    model = SepsisLikeTransformerRegressor(num_features=X.shape[1])
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=STEP_SIZE,
        gamma=LR_GAMMA,
    )

    # --------- Training loop ----------
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            preds = model(xb)

            if torch.isnan(preds).any() or torch.isnan(yb).any():
                raise ValueError("[FATAL] NaN in preds or yb during training")

            loss = criterion(preds, yb)
            if torch.isnan(loss):
                raise ValueError("[FATAL] loss became NaN during training")

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        if epoch % 5 == 0 or epoch == 1 or epoch == MAX_EPOCHS:
            avg_loss = epoch_loss / max(1, n_batches)
            print(
                f"[RUN {run_idx}] Epoch {epoch:03d}/{MAX_EPOCHS} - train MSE {avg_loss:.4f}",
                file=sys.stderr,
            )

    # --------- Evaluation ----------
    model.eval()
    y_pred_list = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            preds = model(xb)

            if torch.isnan(preds).any():
                raise ValueError("[FATAL] NaN in preds during evaluation")

            y_pred_list.append(preds.cpu().numpy())

    if len(y_pred_list) == 0:
        raise ValueError("[FATAL] y_pred_list is empty")

    y_pred = np.concatenate(y_pred_list, axis=0).astype(np.float64).reshape(-1)

    if np.isnan(y_pred).any():
        n_nan_pred = int(np.isnan(y_pred).sum())
        raise ValueError(f"[FATAL] y_pred contains {n_nan_pred} NaN values before computing metrics")

    y_test = y_test.astype(np.float64).reshape(-1)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    madae = median_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    if pearsonr is not None:
        try:
            r = pearsonr(y_test, y_pred)[0]
        except Exception:
            r = np.nan
    else:
        r = np.nan

    metrics = {
        "run": run_idx,
        "random_state": random_state,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "madae": madae,
        "r": r,
        "r2": r2,
    }

    print(
        f"[RUN {run_idx}] MAE={mae:.4f} MSE={mse:.4f} RMSE={rmse:.4f} "
        f"MDAE={madae:.4f} r={r:.4f} R2={r2:.4f}",
        file=sys.stderr,
    )

    return metrics


# ------------------------------
# Main
# ------------------------------

def main():
    X, y, target_col = load_data(DATA_PATH)

    timestamp = make_timestamp_bangkok()
    out_dir = os.path.join(OUT_BASE_DIR, "result", timestamp)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[INFO] Output directory: {out_dir}", file=sys.stderr)
    print(f"[INFO] Target column: {target_col}", file=sys.stderr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] using device = {device}", file=sys.stderr)

    all_metrics = []

    for run_idx in range(1, N_RUNS + 1):
        random_state = BASE_RANDOM_STATE + run_idx
        metrics = train_one_run(X, y, run_idx, random_state, device)
        all_metrics.append(metrics)

    df_runs = pd.DataFrame(all_metrics)

    # summary µ ± σ
    summary = {}
    metric_names = ["mae", "mse", "rmse", "madae", "r", "r2"]
    for m in metric_names:
        summary[f"{m}_mean"] = df_runs[m].mean()
        summary[f"{m}_std"] = df_runs[m].std(ddof=1)

    df_summary = pd.DataFrame([summary])

    # save
    runs_path = os.path.join(out_dir, "metrics_by_run.csv")
    summary_path = os.path.join(out_dir, "metrics_summary.csv")
    config_path = os.path.join(out_dir, "config_used.txt")

    df_runs.to_csv(runs_path, index=False)
    df_summary.to_csv(summary_path, index=False)

    # Save config to JSON file
    config = {
        "DATA_PATH": DATA_PATH,
        "TARGET_COL": target_col,
        "N_RUNS": N_RUNS,
        "TEST_SIZE": TEST_SIZE,
        "BASE_RANDOM_STATE": BASE_RANDOM_STATE,
        "BATCH_SIZE": BATCH_SIZE,
        "LEARNING_RATE": LEARNING_RATE,
        "MAX_EPOCHS": MAX_EPOCHS,
        "STEP_SIZE": STEP_SIZE,
        "LR_GAMMA": LR_GAMMA,
        "D_MODEL": D_MODEL,
        "N_HEAD": N_HEAD,
        "NUM_LAYERS": NUM_LAYERS,
        "FFN_DIM": FFN_DIM,
        "DROPOUT": DROPOUT,
        "DEVICE": str(device),
        "TIMESTAMP": timestamp,
    }
    config_json_path = os.path.join(out_dir, "config.json")
    with open(config_json_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(config_path, "w", encoding="utf-8") as f:
        f.write(f"DATA_PATH = {DATA_PATH}\n")
        f.write(f"TARGET_COL = {target_col}\n")
        f.write(f"N_RUNS = {N_RUNS}\n")
        f.write(f"TEST_SIZE = {TEST_SIZE}\n")
        f.write(f"BASE_RANDOM_STATE = {BASE_RANDOM_STATE}\n")
        f.write(f"BATCH_SIZE = {BATCH_SIZE}\n")
        f.write(f"LEARNING_RATE = {LEARNING_RATE}\n")
        f.write(f"MAX_EPOCHS = {MAX_EPOCHS}\n")
        f.write(f"STEP_SIZE = {STEP_SIZE}\n")
        f.write(f"LR_GAMMA = {LR_GAMMA}\n")
        f.write(f"D_MODEL = {D_MODEL}\n")
        f.write(f"N_HEAD = {N_HEAD}\n")
        f.write(f"NUM_LAYERS = {NUM_LAYERS}\n")
        f.write(f"FFN_DIM = {FFN_DIM}\n")
        f.write(f"DEVICE = {device}\n")
        f.write(f"TIMESTAMP = {timestamp}\n")

    print("[INFO] Benchmark finished", file=sys.stderr)
    print(f"[INFO] metrics_by_run  : {runs_path}", file=sys.stderr)
    print(f"[INFO] metrics_summary: {summary_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
