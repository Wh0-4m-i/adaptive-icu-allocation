"""Kim et al. (Transformer + Skip-CLS) baseline, STAY-LEVEL, on the shared 5 folds.

The model class and every training
hyper-parameter are taken unchanged from Benchmark/4/Benchmark_4_<DS>.py (Kim-style
feature-token transformer; batch 32, Adam 1e-3, StepLR(10, 0.96), 30 fixed epochs, MSE,
no validation / early stopping, exactly as in that script). Only the SAMPLE UNIT changes:
one ICU stay = one row, described by 24-h aggregate features (mean/min/max/std per channel),
with the same preprocessing as the other tabular baselines (median imputation +
StandardScaler, fit on the training folds only).

    python kim_stay_level.py --dataset mimic4
"""
from __future__ import annotations

import argparse
import os
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

BENCH = Path(os.environ.get("PCR_BENCH_DIR", Path(__file__).resolve().parent / "baselines"))
FOLDS = Path(os.environ.get("PCR_RESULTS", Path(__file__).resolve().parents[1] / "results")) / "trace" / "oof"
OUT = Path(os.environ.get("PCR_RESULTS", Path(__file__).resolve().parents[1] / "results")) / "benchmarks" / "bench4_stay"
DATA = Path(os.environ.get("PCR_DATA_ROOT", Path(__file__).resolve().parents[1] / "data"))
CSV = {
    "mimic4": DATA / "mimic-iv/(14) df_mimic_iv_model_regression.csv",
    "mimic3": DATA / "mimic-iii/Regression/(9) df_mimic_iii_regression_model.csv",
    "eicu": DATA / "eicu/(10) df_eicu_model_regression.csv",
}
SUFFIX = {"mimic4": "MIMIC_IV", "mimic3": "MIMIC_III", "eicu": "eICU"}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)          # both scripts guard main() with __name__ == "__main__"
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CSV))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--only-fold", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="smoke test only")
    a = ap.parse_args()
    ds = a.dataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kim = load_module(BENCH / "4" / (f"Benchmark_4_{SUFFIX[ds]}.py" if ds != "eicu" else "Benchmark_4_eICU.py"), f"kim_{ds}")
    b6 = load_module(BENCH / "6" / (f"Benchmark_6_{SUFFIX[ds]}.py" if ds != "eicu" else "Benchmark_6_eICU.py"), f"b6_{ds}")

    # ---- stay-level table: same loader/aggregation as the tabular baselines (Benchmark 6)
    X_ts, y, feat_cols = b6.load_and_prepare_data(str(CSV[ds]), sequence_length=24)
    X = b6.aggregate_timeseries_features(X_ts).astype(np.float64)      # (n_stays, 4 * channels)
    ref = pd.read_csv(FOLDS / f"{ds}_fold_assignment.csv").sort_values("icustay_id").reset_index(drop=True)
    assert len(ref) == len(y), f"cohort mismatch {len(ref)} vs {len(y)}"
    assert np.allclose(ref.real_los_days.to_numpy(), y, rtol=1e-3, atol=1e-3), "targets do not align with fold file"
    ids, fold = ref.icustay_id.to_numpy(), ref.fold.to_numpy()
    print(f"[kim-stay/{ds}] stays={len(y)} aggregated features={X.shape[1]} (alignment with fold file verified)", flush=True)

    epochs = a.epochs or kim.MAX_EPOCHS
    out = OUT / ds
    out.mkdir(parents=True, exist_ok=True)
    rows, pred_full = [], np.full(len(y), np.nan)
    for k in range(1, a.k + 1):
        if a.only_fold and k != a.only_fold:
            continue
        te, tr = fold == k, fold != k
        torch.manual_seed(42 + k); np.random.seed(42 + k)
        imp = SimpleImputer(strategy="median").fit(X[tr])                 # drops all-NaN columns, as in Benchmark 6
        sc = StandardScaler().fit(imp.transform(X[tr]))
        Xtr = sc.transform(imp.transform(X[tr])).astype(np.float32)
        Xte = sc.transform(imp.transform(X[te])).astype(np.float32)
        assert not np.isnan(Xtr).any() and not np.isnan(Xte).any()
        ytr, yte = y[tr].astype(np.float32), y[te].astype(np.float64)

        loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                            batch_size=kim.BATCH_SIZE, shuffle=True, drop_last=True)
        model = kim.SepsisLikeTransformerRegressor(num_features=Xtr.shape[1]).to(device)
        crit = nn.MSELoss()
        opt = torch.optim.Adam(model.parameters(), lr=kim.LEARNING_RATE)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=kim.STEP_SIZE, gamma=kim.LR_GAMMA)
        t0 = time.time()
        for ep in range(1, epochs + 1):
            model.train(); tot = 0.0; nb = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward(); opt.step()
                tot += loss.item(); nb += 1
            sched.step()
            if ep in (1, epochs) or ep % 10 == 0:
                print(f"[kim-stay/{ds}] fold {k} epoch {ep}/{epochs} train MSE {tot/max(nb,1):.3f}", flush=True)
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([model(torch.from_numpy(Xte[i:i + 4096]).to(device)).cpu().numpy()
                                   for i in range(0, len(Xte), 4096)]).astype(np.float64)
        assert not np.isnan(pred).any()
        pred_full[te] = pred
        mse = mean_squared_error(yte, pred)
        rows.append({"fold": k, "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_features": Xtr.shape[1],
                     "mae": mean_absolute_error(yte, pred), "mse": mse, "rmse": float(np.sqrt(mse)),
                     "madae": median_absolute_error(yte, pred), "r2": r2_score(yte, pred),
                     "r": float(np.corrcoef(yte, pred)[0, 1])})
        r = rows[-1]
        print(f"[kim-stay/{ds}] fold {k} held-out: MAE={r['mae']:.4f} RMSE={r['rmse']:.4f} MedAE={r['madae']:.4f} "
              f"time={time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    num = ["mae", "mse", "rmse", "madae", "r2", "r"]
    summ = pd.DataFrame([{"fold": "mean", **df[num].mean().to_dict()}, {"fold": "sd", **df[num].std(ddof=1).to_dict()}])
    tag = "_SMOKE" if (a.only_fold or a.epochs) else ""
    pd.concat([df, summ], ignore_index=True).to_csv(out / f"kim_stay_metrics{tag}.csv", index=False)
    if not tag:
        pd.DataFrame({"icustay_id": ids, "pred_los_days": pred_full, "real_los_days": y, "fold": fold}).to_csv(
            out / "kim_stay_oof_preds.csv", index=False)
        print(f"[kim-stay/{ds}] mean ± SD over folds: MAE {summ.mae[0]:.3f} ± {summ.mae[1]:.3f} | "
              f"RMSE {summ.rmse[0]:.3f} ± {summ.rmse[1]:.3f} | MedAE {summ.madae[0]:.3f} ± {summ.madae[1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
