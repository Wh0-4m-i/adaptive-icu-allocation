"""Variant B of the strict 5-fold OOF Transformer-MoE.

Two changes vs kfold_oof_los.py, nothing else:
  (1) L1 loss on the LOS in DAYS (raw scale) instead of on log1p(LOS);
  (2) the best-validation weights are really restored (deepcopy). In the production
      trainer `best_state = model.state_dict()` aliases the live tensors, so the final
      epoch's weights were returned instead of the best-validation ones.
Same folds (read from <tag>_fold_assignment.csv and asserted identical), same train/val/test
proportions and RNG for the inner validation split, same hyperparameters, scaler and
uncertainty channels. Epoch selection uses the inner validation split only.

Outputs: <tag>_rawL1_oof_los.csv, <tag>_rawL1_kfold_metrics.csv, <tag>_rawL1_fold<k>_pred.npz
"""
from __future__ import annotations
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401

import argparse
import copy
import dataclasses
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from kfold_oof_los import (  # same directory; reuses loaders, paths and pipeline imports
    DATASETS, load_base, load_predictor, _scale_features, _assemble_inputs,
    SequenceDataset, TransformerMoERegressor, RegressionTrainer, compute_regression_metrics,
)


class BestRestoreTrainer(RegressionTrainer):
    """RegressionTrainer whose `fit` really returns the best-validation weights."""

    def fit(self, train_loader, val_loader):
        orig = self.model.state_dict
        self.model.state_dict = lambda *a, **k: copy.deepcopy(orig(*a, **k))
        try:
            return super().fit(train_loader, val_loader)
        finally:
            self.model.state_dict = orig


def run_fold(tr_idx, va_idx, te_idx, imp, std, static, y, moe_cfg, train_cfg, device, scratch):
    tr_seq, va_seq, te_seq, tr_st, va_st, te_st, _ = _scale_features(
        imp[tr_idx], imp[va_idx], imp[te_idx], static[tr_idx], static[va_idx], static[te_idx],
        "robust", scratch)
    mu = std[tr_idx].mean(axis=(0, 1), keepdims=True)
    sig = std[tr_idx].std(axis=(0, 1), keepdims=True) + 1e-6
    cat = lambda seq, ix: np.concatenate([seq, (std[ix] - mu) / sig], axis=-1)
    tr_x, _ = _assemble_inputs(cat(tr_seq, tr_idx), tr_st, None)
    va_x, _ = _assemble_inputs(cat(va_seq, va_idx), va_st, None)
    te_x, _ = _assemble_inputs(cat(te_seq, te_idx), te_st, None)

    tgt = lambda ix: np.clip(y[ix], 0, None)                     # (1) raw-scale target (days)
    bs = train_cfg.batch_size
    tr_l = DataLoader(SequenceDataset(tr_x, tgt(tr_idx), tr_st), batch_size=bs, shuffle=True)
    va_l = DataLoader(SequenceDataset(va_x, tgt(va_idx), va_st), batch_size=bs, shuffle=False)
    te_l = DataLoader(SequenceDataset(te_x, tgt(te_idx), te_st), batch_size=bs, shuffle=False)

    model = TransformerMoERegressor(
        input_dim=tr_x.shape[-1], config=dataclasses.replace(moe_cfg),
        quantiles=train_cfg.quantiles, static_dim=tr_st.shape[-1]).to(device)
    trainer = BestRestoreTrainer(model, dataclasses.replace(train_cfg), device)     # (2)
    hist = trainer.fit(tr_l, va_l)
    best_val = min(e.val["point_loss"] for e in hist.epochs)
    best_ep = int(np.argmin([e.val["point_loss"] for e in hist.epochs])) + 1
    pred = np.clip(trainer.predict(te_l)["point"].reshape(-1), 0.0, None)
    return pred, len(hist.epochs), best_ep, best_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=RESULTS / "trace/oof")
    ap.add_argument("--only-fold", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=None, help="smoke test only")
    a = ap.parse_args()
    tag, sfx = a.dataset, "rawL1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids, y, static, imp, std = load_base(tag, a.out)
    n = len(y)

    art = DATASETS[tag][0]
    _, train_cfg, moe_cfg = load_predictor(art / "checkpoints.pt", input_dim=2 * imp.shape[-1],
                                           static_dim=static.shape[-1])
    if a.max_epochs:
        train_cfg.max_epochs = a.max_epochs
    print(f"[{tag}/{sfx}] moe={moe_cfg}\n[{tag}/{sfx}] train={train_cfg}", flush=True)

    kf = KFold(n_splits=a.k, shuffle=True, random_state=a.seed)
    fold_of = np.zeros(n, dtype=int)
    splits = []
    for k, (tr_all, te) in enumerate(kf.split(np.arange(n)), start=1):
        fold_of[te] = k
        splits.append((tr_all, te))
    ref = pd.read_csv(a.out / f"{tag}_fold_assignment.csv")          # folds must be IDENTICAL to the main run
    assert (ref.icustay_id.to_numpy() == ids).all() and (ref.fold.to_numpy() == fold_of).all(), "fold mismatch"

    n_val = int(np.floor(0.10 * n))
    pred_full = np.full(n, np.nan)
    rows = []
    for k, (tr_all, te) in enumerate(splits, start=1):
        if a.only_fold and k != a.only_fold:
            continue
        cache = a.out / f"{tag}_{sfx}_fold{k}_pred.npz"
        if cache.exists() and not a.max_epochs:
            z = np.load(cache); pred, ep, bep = z["pred"], int(z["epochs"]), int(z["best_epoch"])
            print(f"[{tag}/{sfx}] fold {k}: resumed from cache", flush=True)
        else:
            perm = np.random.default_rng(1000 + k).permutation(tr_all)      # same inner split as the main run
            va, tr = perm[:n_val], perm[n_val:]
            torch.manual_seed(a.seed + k); np.random.seed(a.seed + k)
            t0 = time.time()
            with tempfile.TemporaryDirectory() as scratch:
                pred, ep, bep, bval = run_fold(tr, va, te, imp, std, static, y, moe_cfg, train_cfg, device, Path(scratch))
            print(f"[{tag}/{sfx}] fold {k}: epochs={ep} best_epoch={bep} val_MAE(days)={bval:.4f} "
                  f"time={time.time()-t0:.0f}s", flush=True)
            if not a.max_epochs:
                np.savez(cache, pred=pred, epochs=ep, best_epoch=bep)
        pred_full[te] = pred
        m = compute_regression_metrics(y[te], pred)
        rows.append({"fold": k, "n": len(te), "epochs": ep, "best_epoch": bep, **{kk: float(v) for kk, v in m.items()}})
        print(f"[{tag}/{sfx}] fold {k} held-out: MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} MedAE={m['medae']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("fold", "n", "epochs", "best_epoch")]
    summ = pd.DataFrame([{"fold": "mean", **df[num].mean().to_dict()}, {"fold": "sd", **df[num].std(ddof=1).to_dict()}])
    suffix = "_SMOKE" if (a.max_epochs or a.only_fold) else ""
    pd.concat([df, summ], ignore_index=True).to_csv(a.out / f"{tag}_{sfx}_kfold_metrics{suffix}.csv", index=False)
    if not suffix:
        assert not np.isnan(pred_full).any()
        pd.DataFrame({"icustay_id": ids, "pred_los_days": pred_full, "real_los_days": y, "fold": fold_of}).to_csv(
            a.out / f"{tag}_{sfx}_oof_los.csv", index=False)
        o = compute_regression_metrics(y, pred_full)
        print(f"[{tag}/{sfx}] OOF over ALL {n}: MAE={o['mae']:.4f} RMSE={o['rmse']:.4f} MedAE={o['medae']:.4f}", flush=True)
        print(summ.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
