"""Strict K-fold out-of-fold (OOF) LOS predictions for the Transformer-MoE predictor.

Purpose: every replayed stay must receive a LOS
prediction from a model that never saw that stay's LOS. We therefore split the
WHOLE cohort into K folds; for each fold k the predictor is trained on the
other K-1 folds (10% of the cohort held out of that as an early-stopping
validation set, i.e. the same 70/10/20 proportions as the original protocol)
and then predicts fold k. Concatenating the K held-out predictions gives one
OOF prediction per stay.

Recipe fidelity: the training recipe is the production one. Hyperparameters are
read from the production checkpoint (`checkpoints.pt`), and the scaling, target
transform, uncertainty channels and trainer are the pipeline's own functions.
Only the split differs.

Re-used (not recomputed): the CSDI-imputed values and per-cell uncertainty saved
by the production run. CSDI was trained on the production train split using
FEATURES ONLY (no LOS), so no target information leaks; the limitation is
disclosed in the paper. Scalers and the uncertainty normalisation are re-fit on
each fold's training portion only.

Outputs (under --out):
  <tag>_fold_assignment.csv        icustay_id, fold        (shared with baselines / proxy)
  <tag>_oof_los.csv                icustay_id, pred_los_days, real_los_days, fold
  <tag>_kfold_metrics.csv          per-fold MAE / RMSE / MedAE / ... + mean, SD rows
  <tag>_fold<k>_pred.npz           per-fold cache (lets an interrupted run resume)
"""
from __future__ import annotations
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader


def _config_seed(name: str) -> int:
    """random_state of the production split, read from the dataset's LOS config (single source of truth)."""
    import yaml
    with open(REPO / "configs" / f"los_config_{name}.yaml", encoding="utf-8") as f:
        return int(yaml.safe_load(f)["random_state"])


DATASETS = {
    # tag: (artifacts dir of the production run, csv, random_state of the production split)
    "mimic4": (LOS_ARTIFACTS["mimic4"],
               DATA_ROOT / "mimic-iv/(14) df_mimic_iv_model_regression.csv", _config_seed("mimiciv")),
    "mimic3": (LOS_ARTIFACTS["mimic3"],
               DATA_ROOT / "mimic-iii/Regression/(9) df_mimic_iii_regression_model.csv", _config_seed("mimiciii")),
    # eICU is not replayed through allocation; it is run only so the LOS table (all three
    # datasets) uses one protocol. Static/dynamic columns are auto-detected from the CSV.
    "eicu": (LOS_ARTIFACTS["eicu"],
             DATA_ROOT / "eicu/(10) df_eicu_model_regression.csv", _config_seed("eICU")),
}

sys.path.insert(0, str(LOS_PKG))
from src.data.dataset_loader import prepare_timeseries, load_csv  # type: ignore  # noqa: E402
from src.evaluation.metrics import compute_regression_metrics  # type: ignore  # noqa: E402
from src.models.transformer_moe import TransformerMoERegressor  # type: ignore  # noqa: E402
from src.training.data import SequenceDataset  # type: ignore  # noqa: E402
from src.training.pipeline import (  # type: ignore  # noqa: E402
    _split_indices, _scale_features, _assemble_inputs, load_predictor,
)
from src.training.regression_trainer import RegressionTrainer  # type: ignore  # noqa: E402


def load_base(tag: str, out: Path):
    """Cohort arrays + the production run's saved CSDI outputs re-assembled in cohort order."""
    art, csv, split_seed = DATASETS[tag]
    cache = out / f"{tag}_base_arrays.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)   # caches written before the int cast hold object ids
        return z["ids"].astype(np.int64), z["y"], z["static"], z["imp"], z["std"]
    t0 = time.time()
    print(f"[{tag}] loading table + building series (slow, ~10 min) ...", flush=True)
    batch = prepare_timeseries(load_csv(csv))
    ids = np.asarray(batch.patient_ids).ravel().astype(np.int64)
    y = np.asarray(batch.targets, dtype=float).ravel()
    static = np.asarray(batch.static_numeric, dtype=np.float32)
    n = len(y)
    idx_tr, idx_val, idx_te = _split_indices(n, test_size=0.2, val_size=0.1, random_state=split_seed)
    imp_s = {s: np.load(art / f"imputed_{s}.npy") for s in ("train", "val", "test")}
    std_s = {s: np.load(art / f"std_{s}.npy") for s in ("train", "val", "test")}
    assert sum(v.shape[0] for v in imp_s.values()) == n, "saved CSDI arrays do not cover the cohort"
    imp = np.zeros((n,) + imp_s["train"].shape[1:], np.float32)
    std = np.zeros_like(imp)
    for s, idx in (("train", idx_tr), ("val", idx_val), ("test", idx_te)):
        imp[idx] = imp_s[s]
        std[idx] = std_s[s]
    np.savez(cache, ids=ids, y=y, static=static, imp=imp, std=std)
    print(f"[{tag}] base arrays ready: n={n}, imp={imp.shape} ({time.time()-t0:.0f}s)", flush=True)
    return ids, y, static, imp, std


def run_fold(fold, tr_idx, va_idx, te_idx, imp, std, static, y, moe_cfg, train_cfg, device, scratch):
    """Train on tr_idx (early-stop on va_idx) and predict te_idx. Returns days-scale predictions."""
    import dataclasses
    tr_seq, va_seq, te_seq, tr_st, va_st, te_st, _ = _scale_features(
        imp[tr_idx], imp[va_idx], imp[te_idx],
        static[tr_idx], static[va_idx], static[te_idx],
        "robust", scratch,
    )
    mu = std[tr_idx].mean(axis=(0, 1), keepdims=True)          # uncertainty normalised with
    sig = std[tr_idx].std(axis=(0, 1), keepdims=True) + 1e-6   # the fold's TRAIN statistics only
    cat = lambda seq, ix: np.concatenate([seq, (std[ix] - mu) / sig], axis=-1)
    tr_x, _ = _assemble_inputs(cat(tr_seq, tr_idx), tr_st, None)
    va_x, _ = _assemble_inputs(cat(va_seq, va_idx), va_st, None)
    te_x, _ = _assemble_inputs(cat(te_seq, te_idx), te_st, None)

    fwd = lambda a: np.log1p(np.clip(a, 0, None))               # production target = log1p
    ds = lambda x, ix, st: SequenceDataset(x, fwd(y[ix]), st)
    bs = train_cfg.batch_size
    tr_l = DataLoader(ds(tr_x, tr_idx, tr_st), batch_size=bs, shuffle=True)
    va_l = DataLoader(ds(va_x, va_idx, va_st), batch_size=bs, shuffle=False)
    te_l = DataLoader(ds(te_x, te_idx, te_st), batch_size=bs, shuffle=False)

    model = TransformerMoERegressor(
        input_dim=tr_x.shape[-1], config=dataclasses.replace(moe_cfg),
        quantiles=train_cfg.quantiles, static_dim=tr_st.shape[-1],
    ).to(device)
    trainer = RegressionTrainer(model, dataclasses.replace(train_cfg), device)
    hist = trainer.fit(tr_l, va_l)
    point = trainer.predict(te_l)["point"].reshape(-1)
    pred = np.clip(np.expm1(point), 0.0, None)
    return pred, len(hist.epochs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42, help="fold-assignment seed")
    ap.add_argument("--out", type=Path, default=RESULTS / "trace/oof")
    ap.add_argument("--only-fold", type=int, default=None, help="run a single fold (smoke test)")
    ap.add_argument("--max-epochs", type=int, default=None, help="override epochs (smoke test only)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tag = a.dataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, y, static, imp, std = load_base(tag, a.out)
    n = len(y)

    # Hyperparameters straight from the production checkpoint (recipe fidelity).
    art = DATASETS[tag][0]
    _, train_cfg, moe_cfg = load_predictor(art / "checkpoints.pt", input_dim=2 * imp.shape[-1],
                                           static_dim=static.shape[-1])
    if a.max_epochs:
        train_cfg.max_epochs = a.max_epochs
    print(f"[{tag}] moe={moe_cfg}\n[{tag}] train={train_cfg}", flush=True)

    kf = KFold(n_splits=a.k, shuffle=True, random_state=a.seed)
    fold_of = np.zeros(n, dtype=int)
    splits = []
    for k, (tr_all, te) in enumerate(kf.split(np.arange(n)), start=1):
        fold_of[te] = k
        splits.append((tr_all, te))
    # real_los_days lets the baseline runners verify row alignment against this file.
    pd.DataFrame({"icustay_id": ids, "fold": fold_of, "real_los_days": y}).to_csv(
        a.out / f"{tag}_fold_assignment.csv", index=False)

    n_val = int(np.floor(0.10 * n))                         # 10% of cohort, as in the 70/10/20 protocol
    pred_full = np.full(n, np.nan)
    rows = []
    for k, (tr_all, te) in enumerate(splits, start=1):
        if a.only_fold and k != a.only_fold:
            continue
        cache = a.out / f"{tag}_fold{k}_pred.npz"
        if cache.exists() and not a.max_epochs:
            z = np.load(cache)
            pred, ep = z["pred"], int(z["epochs"])
            print(f"[{tag}] fold {k}: resumed from cache", flush=True)
        else:
            perm = np.random.default_rng(1000 + k).permutation(tr_all)
            va, tr = perm[:n_val], perm[n_val:]
            torch.manual_seed(a.seed + k); np.random.seed(a.seed + k)
            t0 = time.time()
            with tempfile.TemporaryDirectory() as scratch:
                pred, ep = run_fold(k, tr, va, te, imp, std, static, y, moe_cfg, train_cfg, device, Path(scratch))
            print(f"[{tag}] fold {k}: train={len(tr)} val={len(va)} test={len(te)} "
                  f"epochs={ep} time={time.time()-t0:.0f}s", flush=True)
            if not a.max_epochs:
                np.savez(cache, pred=pred, epochs=ep)
        pred_full[te] = pred
        m = compute_regression_metrics(y[te], pred)
        rows.append({"fold": k, "n": len(te), "epochs": ep, **{kk: float(v) for kk, v in m.items()}})
        print(f"[{tag}] fold {k} held-out: MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} MedAE={m['medae']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("fold", "n", "epochs")]
    summ = pd.DataFrame([{"fold": "mean", **df[num].mean().to_dict()},
                         {"fold": "sd", **df[num].std(ddof=1).to_dict()}])
    suffix = "_SMOKE" if (a.max_epochs or a.only_fold) else ""
    pd.concat([df, summ], ignore_index=True).to_csv(a.out / f"{tag}_kfold_metrics{suffix}.csv", index=False)

    if not suffix:
        assert not np.isnan(pred_full).any(), "some stays have no OOF prediction"
        pd.DataFrame({"icustay_id": ids, "pred_los_days": pred_full, "real_los_days": y,
                      "fold": fold_of}).to_csv(a.out / f"{tag}_oof_los.csv", index=False)
        overall = compute_regression_metrics(y, pred_full)
        print(f"[{tag}] OOF over ALL {n} stays: MAE={overall['mae']:.4f} RMSE={overall['rmse']:.4f} "
              f"MedAE={overall['medae']:.4f}", flush=True)
        print(summ.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
