"""Precompute REAL Transformer-MoE LOS predictions for the MIMIC-IV cohort.

The in-loop `LOSPredictor` adapter is a heuristic stub, so to use the genuine
Transformer-MoE in trace mode we run it offline here. We reuse the trained
artifacts (CSDI-imputed values + per-cell uncertainty already saved as .npy,
the fitted RobustScaler, and the predictor checkpoint) and reproduce the exact
22-channel input the model was trained on:

    input = concat( robust_scaled(CSDI_imputed_values)[11ch],
                    train_normalized(CSDI_uncertainty)[11ch] )  -> 22ch
    static = robust_scaled( [gender, age, ethnicity] )          -> 3ch

Output: per-icustay predicted LOS (days) + a verification report (MAE/corr vs
real LOS on the held-out test split; expect MAE ~0.89 d per the paper).
"""
from __future__ import annotations
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch

LOS_PKG = str(LOS_PKG)
ART = Path(str(LOS_ARTIFACTS["mimic3"]))
CSV = str(DATA_ROOT / "mimic-iii/Regression/(9) df_mimic_iii_regression_model.csv")
OUT = Path(str(RESULTS / "trace/transformer_moe_los_mimiciii.csv"))

sys.path.insert(0, LOS_PKG)
from src.data.dataset_loader import prepare_timeseries, load_csv  # type: ignore
from src.training.pipeline import _split_indices, load_predictor  # type: ignore


def main():
    print("[1/6] loading regression table + building time-series batch ...")
    df = load_csv(Path(CSV))
    batch = prepare_timeseries(df)
    ids = np.asarray(batch.patient_ids).ravel()
    y_true = np.asarray(batch.targets, dtype=float).ravel()        # real LOS (days)
    static_num = np.asarray(batch.static_numeric, dtype=np.float32)  # (n,3)
    n = len(y_true)
    print(f"      n={n} stays, static={static_num.shape}, seq_len={batch.sequences.shape[1]}")

    print("[2/6] reassembling saved CSDI imputed values + uncertainty by split ...")
    idx_tr, idx_val, idx_te = _split_indices(n, test_size=0.2, val_size=0.1, random_state=256)
    imp = {s: np.load(ART / f"imputed_{s}.npy") for s in ("train", "val", "test")}
    std = {s: np.load(ART / f"std_{s}.npy") for s in ("train", "val", "test")}
    assert sum(v.shape[0] for v in imp.values()) == n, "saved arrays don't cover all rows"
    C = imp["train"].shape[-1]
    imputed_full = np.zeros((n, batch.sequences.shape[1], C), np.float32)
    std_full = np.zeros_like(imputed_full)
    for s, idx in (("train", idx_tr), ("val", idx_val), ("test", idx_te)):
        imputed_full[idx] = imp[s]
        std_full[idx] = std[s]

    print("[3/6] applying saved RobustScaler + train-normalized uncertainty ...")
    sc = joblib.load(ART / "scaler.pkl")
    seq_scaler, static_scaler = sc["sequence"], sc["static_numeric"]
    T = imputed_full.shape[1]
    seq_scaled = seq_scaler.transform(imputed_full.reshape(n * T, C)).reshape(n, T, C)
    # uncertainty normalized with TRAIN statistics (exactly as in pipeline)
    mu = std["train"].mean(axis=(0, 1), keepdims=True)
    sig = std["train"].std(axis=(0, 1), keepdims=True) + 1e-6
    std_n = (std_full - mu) / sig
    X = np.concatenate([seq_scaled, std_n], axis=-1).astype(np.float32)   # (n,T,22)
    S = static_scaler.transform(static_num).astype(np.float32)            # (n,3)
    print(f"      model input X={X.shape}, static={S.shape}")

    print("[4/6] loading predictor checkpoint ...")
    model, train_cfg, moe_cfg = load_predictor(ART / "checkpoints.pt",
                                               input_dim=X.shape[-1], static_dim=S.shape[-1])
    model.eval()

    print("[5/6] running batched inference ...")
    preds = []
    bs = 2048
    with torch.no_grad():
        for i in range(0, n, bs):
            xb = torch.from_numpy(X[i:i + bs])
            sb = torch.from_numpy(S[i:i + bs])
            out = model(xb, static=sb)
            preds.append(out.point.cpu().numpy().ravel())
    point = np.concatenate(preds)
    los_pred = np.expm1(point)              # target was log1p -> days
    los_pred = np.clip(los_pred, 0.0, None)

    print("[6/6] verifying vs real LOS ...")
    def report(name, idx):
        yt, yp = y_true[idx], los_pred[idx]
        mae = float(np.mean(np.abs(yt - yp)))
        medae = float(np.median(np.abs(yt - yp)))
        corr = float(np.corrcoef(yt, yp)[0, 1])
        print(f"   {name:6s} n={len(idx):6d}  MAE={mae:.3f}d  MedAE={medae:.3f}d  "
              f"corr={corr:.3f}  pred_mean={yp.mean():.2f}  true_mean={yt.mean():.2f}")
    report("ALL", np.arange(n))
    report("train", idx_tr)
    report("val", idx_val)
    report("test", idx_te)   # paper-comparable: expect MedAE ~0.908 d

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"icustay_id": ids, "pred_los_days": los_pred,
                  "real_los_days": y_true}).to_csv(OUT, index=False)
    print(f"\nsaved -> {OUT}  ({n} rows)")


if __name__ == "__main__":
    main()
