from __future__ import annotations
from typing import Dict
import warnings
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y_true, float); p = np.asarray(y_pred, float)
    mask = np.abs(y) > eps
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((p[mask] - y[mask]) / y[mask])) * 100.0)

def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, float); p = np.asarray(y_pred, float)
    denom = np.sum(np.abs(y))
    if denom <= 0:
        return float("nan")
    return float(np.sum(np.abs(p - y)) / denom * 100.0)

def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y_true, float); p = np.asarray(y_pred, float)
    return float(np.mean(2.0 * np.abs(p - y) / (np.abs(y) + np.abs(p) + eps)) * 100.0)
    

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    # 1) cast & flatten
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    # 2) length guard
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(f"y_true and y_pred must have same length, got {y_true.shape[0]} vs {y_pred.shape[0]}")

    # 3) drop non-finite pairs (with warning)
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    dropped = int((~finite).sum())
    total = y_true.size
    if dropped > 0:
        warnings.warn(
            f"compute_regression_metrics: dropped {dropped}/{total} non-finite pairs.",
            RuntimeWarning,
        )
    y_true = y_true[finite]
    y_pred = y_pred[finite]

    if y_true.size == 0:
        raise ValueError("All prediction/target pairs are non-finite after filtering.")

    # 4) core metrics
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    medae = float(np.median(np.abs(y_true - y_pred)))

    # 5) robust % errors
    mape = _safe_mape(y_true, y_pred)
    wape_val = wape(y_true, y_pred)
    smape_val = smape(y_true, y_pred)

    # 6) correlation
    if y_true.size > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = 0.0

    # 7) R^2 (coerce NaN -> 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r2 = float(r2_score(y_true, y_pred))
    if not np.isfinite(r2):
        r2 = 0.0

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "medae": medae,
        "mape": mape,         # safe MAPE
        "wape": wape_val,
        "smape": smape_val,
        "r": r,
        "r2": r2,
    }
    

    