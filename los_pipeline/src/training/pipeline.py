from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.isotonic import IsotonicRegression

from torch.utils.data import DataLoader

from src.visualize.imputation import make_embedding, plot_embedding, save_embedding_csv
from src.training.data import SequenceDataset

from src.data import (
    TimeSeriesBatch,
    compute_missingness_profile,
    load_csv,
    prepare_timeseries,
    subset_batch,
)
from src.utils.config import Config, ensure_out_dir, load_config, resolve_dataset_path
from src.utils.run_management import RunPaths, create_run_directory
from src.csdi import CSDIImputer, CSDITrainingConfig

from src.models.transformer_moe import TransformerMoEConfig, TransformerMoERegressor
from src.training.regression_trainer import RegressionTrainingConfig, RegressionTrainer
from src.evaluation.metrics import compute_regression_metrics
from src.evaluation.plots import (
    plot_calibration,
    plot_expert_time_heatmap,
    plot_expert_usage_bar,
    plot_learning_curves,
    plot_parity,
    plot_residual_histogram,
)
from src.explainability.shap import (
    compute_shap_values,
    save_shap_bar,
    save_shap_beeswarm,
    save_shap_force_plots,
    save_shap_time_heatmap,
    save_shap_time_heatmap_strict,
    save_shap_feature_bar_aggregated, 
    save_shap_bubble_grid
)

from src.counterfactual import generate_counterfactuals_for_features

LOGGER = logging.getLogger(__name__)

# ----------------------------
# Helpers: save/load
# ----------------------------
def save_csdi(csdi: CSDIImputer, ckpt_path: Path, feature_dim: int = 0) -> None:
    assert csdi.model is not None
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": csdi.model.state_dict(),
            "config": dataclasses.asdict(csdi.config),
            "losses": csdi.states.losses,
            "feature_dim": feature_dim,
        },
        ckpt_path,
    )

def load_csdi(ckpt_path: Path, feature_dim: int) -> CSDIImputer:
    state = torch.load(Path(ckpt_path), map_location="cpu")
    saved_cfg = state.get("config", {})
    saved_feature_dim = state.get("feature_dim", 0)
    if saved_feature_dim and saved_feature_dim != feature_dim:
        raise ValueError(
            f"CSDI checkpoint was trained with feature_dim={saved_feature_dim} "
            f"but current data has feature_dim={feature_dim}. "
            f"Re-train the imputer or use a compatible checkpoint."
        )
    config = CSDITrainingConfig(
        hidden_dim=saved_cfg.get("hidden_dim", 256),
        num_heads=saved_cfg.get("num_heads", 4),
        num_layers=saved_cfg.get("num_layers", 3),
        diffusion_steps=saved_cfg.get("diffusion_steps", 50),
        dropout=saved_cfg.get("dropout", 0.2),
    )
    imputer = CSDIImputer(config)
    imputer._build_model(feature_dim)
    imputer.model.load_state_dict(state["model_state"])
    return imputer

# --- Target transforms ---
def _get_target_transform(name: str):
    name = (name or "none").lower()
    if name in ("log1p", "log"):
        fwd = lambda x: np.log1p(np.clip(x, 0, None))
        inv = lambda x: np.expm1(x)
        return fwd, inv, "log1p"
    return (lambda x: x), (lambda x: x), "none"

def save_predictor(
    model: TransformerMoERegressor,
    training_config: "RegressionTrainingConfig",
    moe_config: "TransformerMoEConfig",
    ckpt_path: Path,
) -> None:
    ckpt = {
        "state_dict": model.state_dict(),
        "config": dataclasses.asdict(moe_config),
        "training": dataclasses.asdict(training_config),
    }
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ckpt_path)

def load_predictor(
    ckpt_path: Path, input_dim: int, static_dim: int = 0
) -> Tuple[TransformerMoERegressor, "RegressionTrainingConfig", "TransformerMoEConfig"]:
    state = torch.load(Path(ckpt_path), map_location="cpu")
    moe_cfg = TransformerMoEConfig(**state["config"]) if isinstance(state.get("config"), dict) else TransformerMoEConfig()
    train_section = state.get("training") or {}
    training_cfg = RegressionTrainingConfig(
        loss_type=train_section.get("loss_type", "mse"),
        huber_delta=train_section.get("huber_delta", 1.0),
        quantiles=train_section.get("quantiles", []),
        use_crps=train_section.get("use_crps", False),
        load_balance_alpha=train_section.get("load_balance_alpha", 0.01),
        max_epochs=train_section.get("max_epochs", 100),
        learning_rate=train_section.get("learning_rate", 1e-4),
        weight_decay=train_section.get("weight_decay", 1e-5),
        batch_size=train_section.get("batch_size", 32),
        gradient_clip=train_section.get("gradient_clip", 1.0),
        patience=train_section.get("patience", 15),
        min_delta=train_section.get("min_delta", 1e-4),
        amp=train_section.get("amp", True),
        quantile_weight=train_section.get("quantile_weight", 1.0),
        crps_weight=train_section.get("crps_weight", 1.0),
    )
    model = TransformerMoERegressor(
        input_dim=input_dim,
        config=moe_cfg,
        quantiles=training_cfg.quantiles,
        static_dim=static_dim
    )
    model.load_state_dict(state["state_dict"])  # type: ignore[arg-type]
    return model, training_cfg, moe_cfg

def _split_indices(n_samples: int, test_size: float, val_size: float, random_state: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    test_count = int(np.floor(test_size * n_samples))
    val_count = int(np.floor(val_size * n_samples))
    test_idx = indices[:test_count]
    val_idx = indices[test_count : test_count + val_count]
    train_idx = indices[test_count + val_count :]
    return train_idx, val_idx, test_idx

def _save_missingness(profile, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "missingness.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "overall": profile.overall,
                "per_feature": profile.per_feature,
                "per_timepoint": profile.per_timepoint,
            },
            f,
            indent=2,
        )
    rows = [("overall", "aggregate", profile.overall)]
    rows.extend(("feature", name, value) for name, value in profile.per_feature.items())
    rows.extend(("timepoint", name, value) for name, value in profile.per_timepoint.items())
    pd.DataFrame(rows, columns=["type", "key", "missing_fraction"]).to_csv(reports_dir / "missingness.csv", index=False)

def _save_feature_spec(batch: TimeSeriesBatch, seq_len: int, quantiles: Sequence[float], path: Path) -> None:
    spec = {
        "sequence_length": int(seq_len),
        "dynamic_features": list(batch.feature_names),
        "static_numeric": [] if batch.static_numeric_names is None else list(batch.static_numeric_names),
        "static_categorical": [] if batch.static_categorical_names is None else list(batch.static_categorical_names),
        "quantiles": list(quantiles),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

def _save_config_snapshot(config: Config, dataset_key: str, path: Path, target_name: str) -> None:
    snapshot = dataclasses.asdict(config)
    snapshot["dataset"] = dataset_key
    snapshot.setdefault("preprocessing", {})
    snapshot["preprocessing"]["target"] = target_name
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(snapshot, f)

def _calibrate_with_isotonic(y_true_val, y_pred_val, y_pred_test):
    iso = IsotonicRegression(y_min=0.0, out_of_bounds="clip")
    iso.fit(y_pred_val, y_true_val)
    return iso.predict(y_pred_test), iso

# ----------------------------
# Imputed cleaning + scaling
# ----------------------------
def _finite_or_fallback_imputed(
    arr: np.ndarray,            # (N, T, C)
    masks: np.ndarray,          # (N, T, C)
    train_obs: np.ndarray,      # (N_tr, T, C)
    train_masks: np.ndarray,    # (N_tr, T, C)
    iqr_margin: float = 3.0,
) -> np.ndarray:
    out = np.array(arr, dtype=np.float32, copy=True)
    train_vals = train_obs.copy().astype(np.float32)
    train_vals[train_masks == 0] = np.nan
    flat_train = train_vals.reshape(-1, train_vals.shape[-1])
    feat_med = np.nanmedian(flat_train, axis=0)
    feat_med = np.nan_to_num(feat_med, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Compute per-feature bounds: median ± iqr_margin * IQR
    q25 = np.nanpercentile(flat_train, 25, axis=0).astype(np.float32)
    q75 = np.nanpercentile(flat_train, 75, axis=0).astype(np.float32)
    iqr = np.nan_to_num(q75 - q25, nan=1.0)
    iqr[iqr < 1e-6] = 1.0
    lo = q25 - iqr_margin * iqr
    hi = q75 + iqr_margin * iqr

    replaced_nonfinite = 0
    replaced_oob = 0
    for c in range(out.shape[-1]):
        med_c = float(feat_med[c])
        # Fix non-finite
        bad_c = ~np.isfinite(out[..., c])
        if bad_c.any():
            out[..., c][bad_c] = med_c
            replaced_nonfinite += int(bad_c.sum())
        # Clamp out-of-bounds imputed values (only where originally missing)
        imputed_mask = masks[..., c] == 0
        oob = imputed_mask & ((out[..., c] < lo[c]) | (out[..., c] > hi[c]))
        if oob.any():
            out[..., c][oob] = np.clip(out[..., c][oob], lo[c], hi[c])
            replaced_oob += int(oob.sum())

    if replaced_nonfinite:
        print(f"[impute-clean] replaced {replaced_nonfinite} non-finite values with train feature medians")
    if replaced_oob:
        print(f"[impute-clean] clamped {replaced_oob} out-of-bounds imputed values to [{iqr_margin}×IQR bounds]")
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out

def _clean(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is None:
        return None
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def _scale_features(
    train_seq: np.ndarray,
    val_seq: np.ndarray,
    test_seq: np.ndarray,
    train_static: Optional[np.ndarray],
    val_static: Optional[np.ndarray],
    test_static: Optional[np.ndarray],
    scaler_type: str,
    artifacts_dir: Path,
):
    from sklearn.preprocessing import RobustScaler, StandardScaler
    scaler_cls = RobustScaler if scaler_type == "robust" else StandardScaler
    scalers: Dict[str, object] = {}

    # sequence scaler
    if train_seq is not None and train_seq.size and train_seq.shape[-1] > 0:
        train_seq = _clean(train_seq)
        val_seq   = _clean(val_seq)
        test_seq  = _clean(test_seq)
        seq_scaler = scaler_cls()
        n_train, seq_len, feat_dim = train_seq.shape
        seq_scaler.fit(train_seq.reshape(n_train * seq_len, feat_dim))
        def transform_seq(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
            if arr is None or arr.size == 0 or arr.shape[0] == 0:
                return arr
            _n, _t, _f = arr.shape
            flat = _clean(arr).reshape(_n * _t, _f)
            scaled = seq_scaler.transform(flat)
            return scaled.reshape(_n, _t, _f)
        train_seq = transform_seq(train_seq)
        val_seq   = transform_seq(val_seq)
        test_seq  = transform_seq(test_seq)
        if hasattr(seq_scaler, "scale_"):
            bad = (~np.isfinite(seq_scaler.scale_)) | (seq_scaler.scale_ <= 1e-6)
            if bad.any():
                print(f"[scaler] clamp {int(bad.sum())} bad scales -> 1.0")
                seq_scaler.scale_[bad] = 1.0
        if hasattr(seq_scaler, "mean_"):
            seq_scaler.mean_[~np.isfinite(seq_scaler.mean_)] = 0.0
        scalers["sequence"] = seq_scaler

    # static numeric scaler
    def transform_static(scaler, arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        if arr.size == 0 or arr.shape[0] == 0:
            return arr
        return scaler.transform(arr)

    if train_static is not None and train_static.size:
        static_scaler = scaler_cls()
        train_static = _clean(train_static)
        val_static   = _clean(val_static)
        test_static  = _clean(test_static)
        static_scaler.fit(train_static)
        train_static = transform_static(static_scaler, train_static)
        val_static   = transform_static(static_scaler, val_static)
        test_static  = transform_static(static_scaler, test_static)
        scalers["static_numeric"] = static_scaler

    joblib.dump(scalers, artifacts_dir / "scaler.pkl")

    def as_f32(x):
        return None if x is None else x.astype(np.float32)

    return (
        as_f32(train_seq),
        as_f32(val_seq),
        as_f32(test_seq),
        as_f32(train_static),
        as_f32(val_static),
        as_f32(test_static),
        scalers,
    )

def _encode_static_categorical(
    train_static: Optional[np.ndarray],
    val_static: Optional[np.ndarray],
    test_static: Optional[np.ndarray],
    feature_names: Optional[List[str]],
    artifacts_dir: Path,
):
    if train_static is None or not train_static.size:
        return None, None, None, [], None
    from sklearn.preprocessing import OneHotEncoder
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)
    encoder.fit(train_static)
    joblib.dump(encoder, artifacts_dir / "encoders.pkl")

    def _tx(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None or arr.size == 0:
            return arr
        return encoder.transform(arr).astype(np.float32)

    train_enc = _tx(train_static)
    val_enc   = _tx(val_static)
    test_enc  = _tx(test_static)

    base_names = feature_names or []
    try:
        encoded_names = encoder.get_feature_names_out(base_names).tolist()
    except Exception:
        encoded_names = [f"cat_{i}" for i in range(train_enc.shape[1])] if train_enc is not None else []

    return train_enc, val_enc, test_enc, encoded_names, encoder

def _assemble_inputs(
    dynamic_seq: np.ndarray,
    static_numeric: Optional[np.ndarray],
    static_categorical: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Assemble inputs for model, keeping static separate from dynamic.

    Returns:
        Tuple of (dynamic_features, static_features)
        - dynamic_features: shape (n_samples, seq_len, n_dynamic_features)
        - static_features: shape (n_samples, n_static_features) or None
    """
    # Dynamic features only (no repetition across time)
    dynamic_features = dynamic_seq.astype(np.float32)

    # Combine all static features into single vector per sample
    static_components = []
    if static_numeric is not None and static_numeric.size:
        static_components.append(static_numeric.astype(np.float32))
    if static_categorical is not None and static_categorical.size:
        static_components.append(static_categorical.astype(np.float32))

    static_features = np.concatenate(static_components, axis=-1) if static_components else None

    return dynamic_features, static_features

def _imputation_metrics(
    imputer: CSDIImputer,
    batch: TimeSeriesBatch,
    mask_fraction: float = 0.1,
    n_crps_samples: int = 5,
    crps_max_patients: int = 500,
) -> Dict[str, float]:
    """Compute RMSE, MAE, CRPS and per-feature RMSE on artificially masked val positions.

    Returns a dict with:
      rmse, mae, crps,
      missingness_pct, n_masked_positions,
      per_feature_rmse (Dict[feature_name, rmse])
    """
    sequences = batch.sequences.copy()          # (N, T, C) original scale, NaN at missing
    masks     = batch.masks.copy().astype(np.float32)   # 1=observed, 0=missing
    N, T, C   = sequences.shape
    feat_names = list(batch.feature_names) if batch.feature_names else [f"f{c}" for c in range(C)]

    rng = np.random.default_rng(42)
    sel = (rng.random(sequences.shape) < mask_fraction) & (masks == 1)  # bool (N,T,C)
    target_flat = sequences[sel]        # original-scale ground truth at masked positions

    n_masked = int(sel.sum())
    if n_masked == 0:
        nan_dict: Dict[str, float] = {"rmse": float("nan"), "mae": float("nan"), "crps": float("nan"),
                                       "missingness_pct": float("nan"), "n_masked_positions": 0}
        nan_dict["per_feature_rmse"] = {}   # type: ignore[assignment]
        return nan_dict

    missingness_pct = float((masks == 0).sum() / masks.size * 100)

    # ---- helper: build degraded tensors ----
    def _make_tensors(degraded_np: np.ndarray, degraded_masks_np: np.ndarray):
        cond_np = degraded_np * degraded_masks_np
        return (
            torch.tensor(degraded_np,      dtype=torch.float32, device=imputer.device),
            torch.tensor(cond_np,          dtype=torch.float32, device=imputer.device),
            torch.tensor(degraded_masks_np,dtype=torch.float32, device=imputer.device),
            cond_np,
        )

    def _prepare_degraded(seqs, msk, mask_sel):
        deg = seqs.copy()
        deg[mask_sel] = 0.0
        dmsk = msk.copy()
        dmsk[mask_sel] = 0.0
        return deg, dmsk

    degraded, degraded_masks = _prepare_degraded(sequences, masks, sel)

    # ---- point estimate (avg of 4 samples) for RMSE / MAE ----
    base_t, cond_t, mask_t, cond_np = _make_tensors(degraded, degraded_masks)
    with torch.no_grad():
        sampled = imputer.sample(base_t, cond_t, mask_t, num_samples=4).cpu().numpy()
    sampled = np.clip(
        np.nan_to_num(sampled, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0
    ).astype(np.float32)
    completed = cond_np + (1.0 - degraded_masks) * sampled

    pred_flat = completed[sel]
    err = pred_flat - target_flat
    finite = np.isfinite(err)
    rmse = float(np.sqrt(np.mean(err[finite] ** 2))) if finite.any() else float("nan")
    mae  = float(np.mean(np.abs(err[finite])))       if finite.any() else float("nan")

    # ---- per-feature RMSE ----
    per_feat: Dict[str, float] = {}
    for ci, fname in enumerate(feat_names):
        sel_c   = sel[:, :, ci]                          # (N, T)
        tgt_c   = sequences[:, :, ci][sel_c]
        pred_c  = completed[:, :, ci][sel_c]
        e_c     = pred_c - tgt_c
        fin_c   = np.isfinite(e_c)
        per_feat[fname] = float(np.sqrt(np.mean(e_c[fin_c] ** 2))) if fin_c.any() else float("nan")

    # ---- CRPS on a subset of patients ----
    idx_sub  = rng.choice(N, size=min(crps_max_patients, N), replace=False)
    seqs_sub  = sequences[idx_sub]
    masks_sub = masks[idx_sub]
    sel_sub   = sel[idx_sub]
    n_sub_masked = int(sel_sub.sum())
    crps = float("nan")
    if n_sub_masked > 0:
        deg_sub, dmsk_sub = _prepare_degraded(seqs_sub, masks_sub, sel_sub)
        _, cond_t_s, mask_t_s, cond_np_s = _make_tensors(deg_sub, dmsk_sub)
        base_t_s = torch.tensor(deg_sub, dtype=torch.float32, device=imputer.device)
        tgt_sub  = seqs_sub[sel_sub]           # (n_sub_masked,)

        indiv_preds = []                       # list of (n_sub_masked,) in original scale
        with torch.no_grad():
            for _ in range(n_crps_samples):
                s = imputer.sample(base_t_s, cond_t_s, mask_t_s, num_samples=1).cpu().numpy()
                s = np.clip(np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float32)
                comp_s = cond_np_s + (1.0 - dmsk_sub) * s
                indiv_preds.append(comp_s[sel_sub])

        K      = len(indiv_preds)
        preds  = np.stack(indiv_preds, axis=0)   # (K, n_sub_masked)

        # CRPS energy form: E|X-y| - 0.5 * E|X-X'|
        mae_part = float(np.mean(np.abs(preds - tgt_sub[np.newaxis, :])))
        spread_sum, n_pairs = 0.0, 0
        for j in range(K):
            for k in range(j + 1, K):
                spread_sum += float(np.mean(np.abs(preds[j] - preds[k])))
                n_pairs += 1
        spread_part = spread_sum / n_pairs if n_pairs > 0 else 0.0
        crps = mae_part - 0.5 * spread_part

    result: Dict[str, float] = {
        "rmse":               rmse,
        "mae":                mae,
        "crps":               crps,
        "missingness_pct":    missingness_pct,
        "n_masked_positions": float(n_masked),
    }
    result["per_feature_rmse"] = per_feat   # type: ignore[assignment]
    return result

def _run_cross_validation(
    features: np.ndarray,
    targets: np.ndarray,
    moe_config: TransformerMoEConfig,
    training_config: RegressionTrainingConfig,
    device: torch.device,
    run_paths: RunPaths,
    folds: int,
    random_state: int,
    static: Optional[np.ndarray] = None,
) -> Dict[str, Path]:
    from sklearn.model_selection import KFold
    from torch.utils.data import DataLoader, Subset

    static_dim = 0 if static is None else static.shape[-1]
    dataset = SequenceDataset(features, targets, static)
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    fold_records: List[Dict[str, object]] = []

    for fold_idx, (train_indices, val_indices) in enumerate(kf.split(features), start=1):
        LOGGER.info("CV fold %d/%d (train=%d, val=%d)", fold_idx, folds, len(train_indices), len(val_indices))
        fold_model = TransformerMoERegressor(
            input_dim=features.shape[-1],
            config=dataclasses.replace(moe_config),
            quantiles=training_config.quantiles,
            static_dim=static_dim,
        ).to(device)
        fold_config = dataclasses.replace(training_config)
        trainer = RegressionTrainer(fold_model, fold_config, device)
        train_loader = DataLoader(Subset(dataset, train_indices.tolist()), batch_size=fold_config.batch_size, shuffle=True)
        val_loader = DataLoader(Subset(dataset, val_indices.tolist()), batch_size=fold_config.batch_size, shuffle=False)
        trainer.fit(train_loader, val_loader)
        fold_metrics = trainer.evaluate(val_loader)
        record: Dict[str, object] = {"fold": int(fold_idx)}
        record.update({key: float(value) for key, value in fold_metrics.items()})
        fold_records.append(record)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not fold_records:
        return {}

    df = pd.DataFrame(fold_records)
    folds_path = run_paths.reports / "cv_metrics.csv"
    df.to_csv(folds_path, index=False)
    metric_cols = [col for col in df.columns if col != "fold"]
    summary_stats = {
        "mean": {key: float(df[key].mean()) for key in metric_cols},
        "std": {key: float(df[key].std(ddof=0)) for key in metric_cols},
    }
    summary_path = run_paths.reports / "cv_metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)
    LOGGER.info("CV mean metrics: %s", summary_stats["mean"])
    return {"fold_metrics": folds_path, "summary": summary_path}

def _save_metrics(metrics: Dict[str, float], reports_dir: Path, scale_label: str) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {"scale": scale_label}
    payload.update({k: float(v) for k, v in metrics.items()})
    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    pd.DataFrame([(k, v) for k, v in payload.items()], columns=["metric", "value"]).to_csv(
        reports_dir / "metrics.csv", index=False
    )

def _save_model_card(
    reports_dir: Path,
    dataset_key: str,
    metrics: Dict[str, float],
    imputation_metrics: Dict[str, object],
    config: Config,
    shap_top: Sequence[str],
    scale_label: str,
    data_stats: Optional[Dict[str, object]] = None,
) -> None:
    import datetime
    card_path = reports_dir / "model_card.md"

    def _fmt(v: object) -> str:
        if isinstance(v, float):
            if np.isnan(v):
                return "N/A"
            return f"{v:.4f}"
        return str(v)

    with open(card_path, "w", encoding="utf-8") as f:
        f.write("# ICU LOS Prediction — Model Card\n\n")
        f.write(f"**Dataset:** `{dataset_key}`  \n")
        f.write(f"**Generated:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}  \n\n")

        # --- Data statistics ---
        if data_stats:
            f.write("## Data Statistics\n\n")
            f.write("| Property | Value |\n|---|---|\n")
            for k, v in data_stats.items():
                f.write(f"| {k} | {v} |\n")
            f.write("\n")

        # --- Predictor performance ---
        f.write("## Predictor Performance\n\n")
        f.write(f"> Metrics reported on **{scale_label}** scale\n\n")
        PRED_ORDER = ["mae", "rmse", "medae", "mse", "mape", "wape", "smape", "r", "r2"]
        f.write("| Metric | Value |\n|---|---|\n")
        for key in PRED_ORDER:
            if key in metrics:
                f.write(f"| {key.upper()} | {_fmt(metrics[key])} |\n")
        for key, val in metrics.items():
            if key not in PRED_ORDER:
                f.write(f"| {key} | {_fmt(val)} |\n")
        f.write("\n")

        # --- Imputation quality ---
        f.write("## Imputation Quality\n\n")
        f.write("> Evaluated on 10% of randomly held-out observed positions in the validation set.\n")
        f.write("> CRPS estimated on up to 500 patients with 5 independent diffusion samples.\n\n")

        imp_scalars = {k: v for k, v in imputation_metrics.items() if k != "per_feature_rmse"}
        per_feat    = imputation_metrics.get("per_feature_rmse", {})

        IMP_LABELS = {
            "rmse":               ("RMSE",               "Root mean squared error on masked positions (original scale)"),
            "mae":                ("MAE",                "Mean absolute error on masked positions (original scale)"),
            "crps":               ("CRPS",               "Continuous Ranked Probability Score — measures probabilistic calibration"),
            "missingness_pct":    ("Missingness %",       "Fraction of values originally missing in the validation set"),
            "n_masked_positions": ("Positions evaluated", "Number of artificially masked positions used for evaluation"),
        }
        f.write("| Metric | Value | Description |\n|---|---|---|\n")
        for key, (label, desc) in IMP_LABELS.items():
            if key in imp_scalars:
                v = imp_scalars[key]
                if key == "n_masked_positions":
                    val_str = str(int(v)) if isinstance(v, float) and not np.isnan(v) else "N/A"
                elif key == "missingness_pct":
                    val_str = f"{v:.1f}%" if isinstance(v, float) and not np.isnan(v) else "N/A"
                else:
                    val_str = _fmt(v)
                f.write(f"| {label} | {val_str} | {desc} |\n")
        f.write("\n")

        if per_feat:
            f.write("### Per-Feature Imputation RMSE\n\n")
            f.write("| Feature | RMSE |\n|---|---|\n")
            sorted_feats = sorted(per_feat.items(), key=lambda x: (np.isnan(x[1]) if isinstance(x[1], float) else False, x[1]))
            for fname, frmse in sorted_feats:
                f.write(f"| {fname} | {_fmt(frmse)} |\n")
            f.write("\n")

        # --- Configuration ---
        f.write("## Configuration\n\n")
        f.write("| Parameter | Value |\n|---|---|\n")
        f.write(f"| Loss function | {config.training.loss} |\n")
        f.write(f"| Quantiles | {config.training.quantiles or 'None'} |\n")
        f.write(f"| MoE Top-k | {config.training.moe_top_k} |\n")
        f.write(f"| Load-balance α | {config.training.load_balance_alpha} |\n")
        f.write(f"| Scaler | {config.preprocessing.scaler} |\n")
        f.write(f"| Target transform | {config.preprocessing.target or 'none'} |\n")
        if getattr(config.training, "k_folds", 0) > 1:
            f.write(f"| CV folds | {config.training.k_folds} |\n")
        f.write("\n")

        # --- Top SHAP features ---
        if shap_top:
            f.write("## Top SHAP Features\n\n")
            f.write("| Rank | Feature |\n|---|---|\n")
            for rank, name in enumerate(shap_top[:15], 1):
                f.write(f"| {rank} | `{name}` |\n")
            f.write("\n")

        # --- Notes ---
        f.write("## Notes\n\n")
        f.write("- Transformer encoder with Mixture-of-Experts feed-forward layers.\n")
        f.write("- CSDI diffusion imputer handles heavy missingness in time-series ICU data.\n")
        f.write("- CRPS < MAE indicates well-calibrated probabilistic imputation.\n")
        f.write("- Imputation RMSE is computed after averaging 4 diffusion samples with z-score clipping (±10σ).\n")

# ----------------------------
# Main pipeline
# ----------------------------
def run_unified_pipeline(
    config_path: str | Path,
    dataset_key: str,
    *,
    quantiles_override: Optional[List[float]] = None,
    topk_override: Optional[int] = None,
    run_eval: bool = True,
    run_explain: bool = True,
    run_counterfactuals: bool = True,
    train_imputer: bool = True,
    train_predictor: bool = True,
    load_imputed_from: Optional[str] = None,  # path to previous run artifacts dir
) -> Dict[str, object]:
    # ----------------------------
    # Load config and prepare run
    # ----------------------------
    config: Config = load_config(config_path)

    target_name = config.preprocessing.target
    tform, inv, target_name = _get_target_transform(target_name)

    imputer_ckpt = Path(config.imputer.ckpt)
    predictor_ckpt = Path(config.predictor.ckpt)

    if quantiles_override is not None:
        config.training.quantiles = sorted(quantiles_override)
        config.training.use_crps = bool(config.training.quantiles)
    if topk_override is not None:
        config.training.moe_top_k = int(topk_override)

    out_dir = ensure_out_dir(config)
    run_paths: RunPaths = create_run_directory(out_dir, dataset_key)
    log_path = run_paths.logs / "pipeline.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8")],
    )
    LOGGER.info("Run directory: %s", run_paths.root)

    _save_config_snapshot(config, dataset_key, run_paths.artifacts / "config_resolved.yaml", target_name)

    # ----------------------------
    # Load dataset
    # ----------------------------
    dataset_path = resolve_dataset_path(config, dataset_key)
    LOGGER.info("Loading dataset: %s", dataset_path)
    df = load_csv(dataset_path)
    batch = prepare_timeseries(df)
    LOGGER.info(
        "Loaded %d patients, sequence length %d, features %d",
        batch.sequences.shape[0], batch.sequences.shape[1], batch.sequences.shape[2],
    )

    # Missingness report
    missingness = compute_missingness_profile(batch)
    _save_missingness(missingness, run_paths.reports)

    # ----------------------------
    # Target filtering + optional clip
    # ----------------------------
    valid_mask = ~np.isnan(batch.targets)
    if not np.any(valid_mask):
        raise ValueError("No ICU LOS targets available after preprocessing.")
    orig_targets_full = batch.targets.copy()
    batch = subset_batch(batch, np.where(valid_mask)[0])
    orig_targets_full = orig_targets_full[valid_mask]

    clip_on = getattr(config.preprocessing, "clip_target", False)
    clip_max = getattr(config.preprocessing, "clip_target_max", None)
    if clip_on and clip_max is not None:
        batch.targets = np.clip(batch.targets, 0.0, float(clip_max))

    _save_feature_spec(batch, batch.sequences.shape[1], config.training.quantiles, run_paths.artifacts / "feature_spec.json")

    # ----------------------------
    # Split train val test
    # ----------------------------
    n_samples = batch.sequences.shape[0]
    train_idx, val_idx, test_idx = _split_indices(
        n_samples, test_size=0.2, val_size=0.1, random_state=config.random_state
    )
    train_batch = subset_batch(batch, train_idx)
    val_batch   = subset_batch(batch, val_idx)
    test_batch  = subset_batch(batch, test_idx)

    orig_train = orig_targets_full[train_idx]
    orig_val   = orig_targets_full[val_idx]
    orig_test  = orig_targets_full[test_idx]

    # Bounds for counterfactuals: p5–p95 of observed training values to avoid
    # implausible extrapolation (e.g. glucose grid 10–893 → ~70–400 mg/dL).
    feature_bounds: Dict[str, Tuple[float, float]] = {}
    for idx, name in enumerate(train_batch.feature_names):
        values = train_batch.sequences[:, :, idx]
        finite = values[np.isfinite(values)]
        if finite.size:
            feature_bounds[name] = (
                float(np.percentile(finite, 5)),
                float(np.percentile(finite, 95)),
            )
        else:
            feature_bounds[name] = (0.0, 0.0)

    if not config.profiling.enable:
        run_explain = False
        run_counterfactuals = False

    # ----------------------------
    # CSDI: train or load (no z-score pre-scaling)
    # ----------------------------
    if train_imputer:
        print("PIPELINE Training CSDI...")
        csdi_config = CSDITrainingConfig(
            max_epochs=100,
            batch_size=64,
            learning_rate=1e-3,
            patience=50,
        )
        csdi_imputer = CSDIImputer(csdi_config)
        csdi_imputer.fit(train_batch, artifacts_dir=run_paths.artifacts)
        joblib.dump(csdi_imputer.states.losses, run_paths.logs / "csdi_training_losses.pkl")
        save_csdi(csdi_imputer, imputer_ckpt, feature_dim=train_batch.sequences.shape[-1])
        csdi_mode = "trained"
    else:
        if not Path(imputer_ckpt).exists():
            raise FileNotFoundError("CSDI checkpoint not found. Train first or set imputer.ckpt in config.")
        print("PIPELINE Loading CSDI from ckpt")
        csdi_imputer = load_csdi(Path(imputer_ckpt), feature_dim=train_batch.sequences.shape[-1])
        csdi_mode = "loaded"

    # ----------------------------
    # Impute with CSDI (direct, no z-score)
    # ----------------------------
    if load_imputed_from is not None:
        # ----------------------------
        # Fast path: load cached imputed arrays from a previous run
        # ----------------------------
        src = Path(load_imputed_from)
        LOGGER.info("Loading cached imputed arrays from %s", src)
        train_imputed = np.load(src / "imputed_train.npy")
        val_imputed   = np.load(src / "imputed_val.npy")
        test_imputed  = np.load(src / "imputed_test.npy")
        # Copy to current run's artifacts
        np.save(run_paths.artifacts / "imputed_train.npy", train_imputed)
        np.save(run_paths.artifacts / "imputed_val.npy",   val_imputed)
        np.save(run_paths.artifacts / "imputed_test.npy",  test_imputed)
    else:
        LOGGER.info("Imputing datasets (num_samples=4)")
        train_imputed = csdi_imputer.impute(train_batch, num_samples=4)
        val_imputed   = csdi_imputer.impute(val_batch,   num_samples=4)
        test_imputed  = csdi_imputer.impute(test_batch,  num_samples=4)

        # Clean non finite
        train_imputed = _finite_or_fallback_imputed(train_imputed, train_batch.masks, train_batch.sequences, train_batch.masks)
        val_imputed   = _finite_or_fallback_imputed(val_imputed,   val_batch.masks,   train_batch.sequences, train_batch.masks)
        test_imputed  = _finite_or_fallback_imputed(test_imputed,  test_batch.masks,  train_batch.sequences, train_batch.masks)

        for nm, arr in [("train_imputed", train_imputed), ("val_imputed", val_imputed), ("test_imputed", test_imputed)]:
            bad = ~np.isfinite(arr)
            if bad.any():
                raise RuntimeError(f"[{nm}] still has non finite values: nan={np.isnan(arr).sum()}, inf={np.isinf(arr).sum()}")

        # Persist imputed arrays
        np.save(run_paths.artifacts / "imputed_train.npy", train_imputed)
        np.save(run_paths.artifacts / "imputed_val.npy",   val_imputed)
        np.save(run_paths.artifacts / "imputed_test.npy",  test_imputed)

    # ----------------------------
    # 2D projections of imputed
    # ----------------------------
    X_vis = np.concatenate([train_imputed, val_imputed, test_imputed], axis=0)
    split_label = np.concatenate([
        np.full(train_imputed.shape[0], 0),
        np.full(val_imputed.shape[0],   1),
        np.full(test_imputed.shape[0],  2),
    ], axis=0)

    miss_ratio = []
    for _, msk in [(train_imputed, train_batch.masks),
                   (val_imputed,   val_batch.masks),
                   (test_imputed,  test_batch.masks)]:
        mr = 1.0 - msk.reshape(msk.shape[0], -1).mean(axis=1)
        miss_ratio.append(mr)
    miss_ratio = np.concatenate(miss_ratio, axis=0)

    max_vis = 5000
    if X_vis.shape[0] > max_vis:
        rng = np.random.default_rng(config.random_state)
        idx = rng.choice(X_vis.shape[0], size=max_vis, replace=False)
        X_vis_s, split_label_s, miss_ratio_s = X_vis[idx], split_label[idx], miss_ratio[idx]
    else:
        idx = None
        X_vis_s, split_label_s, miss_ratio_s = X_vis, split_label, miss_ratio

    Z2_tsne, Zpca = make_embedding(X_vis_s, method="tsne", pca_n=50, random_state=config.random_state)
    plot_embedding(Z2_tsne, run_paths.plots / "imputed_tsne_missingness.png",
                   title="Imputed t-SNE colored by missingness ratio", color=miss_ratio_s, cmap="plasma")
    save_embedding_csv(Z2_tsne, run_paths.reports / "imputed_tsne.csv",
                       extra_cols={"split": split_label_s, "missingness": miss_ratio_s})

    Z2_pca, _ = make_embedding(X_vis_s, method="pca", pca_n=2, random_state=config.random_state)
    plot_embedding(Z2_pca, run_paths.plots / "imputed_pca_missingness.png",
                   title="Imputed PCA colored by missingness ratio", color=miss_ratio_s, cmap="plasma")
    save_embedding_csv(Z2_pca, run_paths.reports / "imputed_pca.csv",
                       extra_cols={"split": split_label_s, "missingness": miss_ratio_s})

    try:
        Z2_umap, _ = make_embedding(X_vis_s, method="umap", pca_n=50, random_state=config.random_state)
        plot_embedding(Z2_umap, run_paths.plots / "imputed_umap_missingness.png",
                       title="Imputed UMAP colored by missingness ratio", color=miss_ratio_s, cmap="plasma")
        save_embedding_csv(Z2_umap, run_paths.reports / "imputed_umap.csv",
                           extra_cols={"split": split_label_s, "missingness": miss_ratio_s})
    except Exception as e:
        print(f"[viz] UMAP skipped: {e}")

    # ----------------------------
    # Imputation Uncertainty
    # ----------------------------
    N_UNC = min(3, int(getattr(csdi_imputer.config, "samples_per_point", 4)))

    def _multi_impute(imputer, batch, times=N_UNC):
        outs = []
        for _ in range(times):
            out = imputer.impute(batch, num_samples=1, batch_size=8, use_amp=True)
            outs.append(out)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return np.stack(outs, axis=0)  # (S, N, T, C)

    if load_imputed_from is not None:
        src = Path(load_imputed_from)
        std_files = [src / "std_train.npy", src / "std_val.npy", src / "std_test.npy"]
        if all(p.exists() for p in std_files):
            std_train = np.load(src / "std_train.npy")
            std_val   = np.load(src / "std_val.npy")
            std_test  = np.load(src / "std_test.npy")
            LOGGER.info("Loaded cached uncertainty arrays from %s", src)
        else:
            # std_*.npy not present (older run) — use zeros (no uncertainty channels)
            LOGGER.warning("std_*.npy not found in %s — uncertainty channels set to zero", src)
            std_train = np.zeros_like(train_imputed)
            std_val   = np.zeros_like(val_imputed)
            std_test  = np.zeros_like(test_imputed)
    else:
        stack_train = _multi_impute(csdi_imputer, train_batch, times=N_UNC)
        stack_val   = _multi_impute(csdi_imputer, val_batch,   times=N_UNC)
        stack_test  = _multi_impute(csdi_imputer, test_batch,  times=N_UNC)

        # Imputation uncertainty: per-position std across S independent CSDI runs
        std_train = stack_train.std(axis=0)   # (N_train, T, C)
        std_val   = stack_val.std(axis=0)     # (N_val,   T, C)
        std_test  = stack_test.std(axis=0)    # (N_test,  T, C)

        # Persist uncertainty arrays for future fast-path runs
        np.save(run_paths.artifacts / "std_train.npy", std_train)
        np.save(run_paths.artifacts / "std_val.npy",   std_val)
        np.save(run_paths.artifacts / "std_test.npy",  std_test)

    def _mean_uncertainty(sd: np.ndarray) -> np.ndarray:
        """Mean per-position std across T and C → scalar per patient."""
        return sd.reshape(sd.shape[0], -1).mean(axis=1)

    u_train = _mean_uncertainty(std_train)
    u_val   = _mean_uncertainty(std_val)
    u_test  = _mean_uncertainty(std_test)
    u_all   = np.concatenate([u_train, u_val, u_test], axis=0)
    u_all_s = u_all[idx] if idx is not None else u_all

    plot_embedding(
        Z2_tsne,
        run_paths.plots / "imputed_tsne_uncertainty.png",
        title="Imputed t-SNE colored by uncertainty",
        color=u_all_s,
        cmap="magma",
    )
    save_embedding_csv(
        Z2_tsne,
        run_paths.reports / "imputed_tsne_uncertainty.csv",
        extra_cols={"split": split_label_s, "uncertainty": u_all_s},
    )

    # Imputation quality metrics (RMSE, MAE, CRPS, per-feature RMSE)
    LOGGER.info("Computing imputation quality metrics...")
    imputation_metrics = _imputation_metrics(csdi_imputer, val_batch)
    imputation_rmse = imputation_metrics.get("rmse", float("nan"))   # keep for legacy compat
    imp_json = {k: (v if not isinstance(v, float) else (None if np.isnan(v) else round(float(v), 6)))
                for k, v in imputation_metrics.items() if k != "per_feature_rmse"}
    imp_json["per_feature_rmse"] = {
        k: (None if isinstance(v, float) and np.isnan(v) else round(float(v), 6))
        for k, v in (imputation_metrics.get("per_feature_rmse") or {}).items()
    }
    with open(run_paths.reports / "imputation.json", "w", encoding="utf-8") as f:
        json.dump(imp_json, f, indent=2)

    # ----------------------------
    # Early exit for impute-only mode
    # ----------------------------
    if not train_predictor and not run_eval and not run_explain and not run_counterfactuals:
        LOGGER.info("Impute-only mode: skipping predictor, eval, explain, counterfactuals.")
        print("PIPELINE Impute-only complete. Artifacts saved to:", run_paths.artifacts)
        return {
            "run_root": str(run_paths.root),
            "metrics": {},
            "log_file": str(log_path),
            "artifacts": {name: str(path) for name, path in run_paths.as_dict().items()},
            "shap_top_features": [],
            "counterfactuals": [],
            "csdi_mode": csdi_mode,
            "predictor_mode": "skipped",
            "imputation_rmse": imputation_rmse,
            "imputation_metrics": imputation_metrics,
        }

    # ----------------------------
    # Scale and assemble predictor inputs
    # ----------------------------
    LOGGER.info("Scaling features")
    (
        train_seq_scaled,
        val_seq_scaled,
        test_seq_scaled,
        train_static_scaled,
        val_static_scaled,
        test_static_scaled,
        scalers,
    ) = _scale_features(
        train_imputed, val_imputed, test_imputed,
        train_batch.static_numeric, val_batch.static_numeric, test_batch.static_numeric,
        config.preprocessing.scaler, run_paths.artifacts,
    )

    # Normalize imputation uncertainty per-feature using training statistics
    _std_mu  = std_train.mean(axis=(0, 1), keepdims=True)   # (1, 1, C)
    _std_sig = std_train.std(axis=(0, 1),  keepdims=True) + 1e-6
    std_train_n = (std_train - _std_mu) / _std_sig
    std_val_n   = (std_val   - _std_mu) / _std_sig
    std_test_n  = (std_test  - _std_mu) / _std_sig

    # Save pre-concat (N, T, C) for counterfactuals which do their own augmentation internally
    test_seq_scaled_for_cfx = test_seq_scaled.copy()

    # Append as additional dynamic channels: (N, T, C) → (N, T, 2*C)
    train_seq_scaled = np.concatenate([train_seq_scaled, std_train_n], axis=-1)
    val_seq_scaled   = np.concatenate([val_seq_scaled,   std_val_n],   axis=-1)
    test_seq_scaled  = np.concatenate([test_seq_scaled,  std_test_n],  axis=-1)

    (
        train_static_cat,
        val_static_cat,
        test_static_cat,
        static_cat_feature_names,
        encoder,
    ) = _encode_static_categorical(
        train_batch.static_categorical,
        val_batch.static_categorical,
        test_batch.static_categorical,
        train_batch.static_categorical_names,
        run_paths.artifacts,
    )

    train_features, train_static = _assemble_inputs(train_seq_scaled, train_static_scaled, train_static_cat)
    val_features, val_static     = _assemble_inputs(val_seq_scaled,   val_static_scaled,   val_static_cat)
    test_features, test_static   = _assemble_inputs(test_seq_scaled,  test_static_scaled,  test_static_cat)

    # ----------------------------
    # Targets transform
    # ----------------------------
    y_train = tform(train_batch.targets.copy())
    y_val   = tform(val_batch.targets.copy())
    y_test  = tform(test_batch.targets.copy())

    use_orig = bool(getattr(config.preprocessing, "eval_use_original_target", True))
    scale_label = "original" if use_orig else target_name

    # ----------------------------
    # Build and train predictor
    # ----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    moe_config = TransformerMoEConfig(
        moe_top_k=config.training.moe_top_k,
        load_balance_alpha=config.training.load_balance_alpha,
        dropout=config.training.dropout,
        num_experts=config.training.num_experts,
        d_model=config.training.d_model,
        num_layers=config.training.num_layers,
        expert_hidden_dim=config.training.expert_hidden_dim,
    )
    training_config = RegressionTrainingConfig(
        loss_type=config.training.loss,
        huber_delta=config.training.huber_delta,
        quantiles=config.training.quantiles,
        use_crps=config.training.use_crps,
        load_balance_alpha=config.training.load_balance_alpha,
        max_epochs=config.training.max_epochs,
        patience=config.training.patience,
        min_delta=config.training.min_delta,
        batch_size=config.training.batch_size,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        gradient_clip=config.training.gradient_clip,
        amp=config.training.amp,
        quantile_weight=config.training.quantile_weight,
        crps_weight=config.training.crps_weight,
    )

    cv_reports: Optional[Dict[str, Path]] = None
    if train_predictor and config.training.k_folds > 1:
        train_val_features = np.concatenate([train_features, val_features], axis=0)
        train_val_targets  = np.concatenate([y_train, y_val], axis=0)
        train_val_static = None
        if train_static is not None and val_static is not None:
            train_val_static = np.concatenate([train_static, val_static], axis=0)
        if train_val_targets.shape[0] >= config.training.k_folds:
            cv_reports = _run_cross_validation(
                train_val_features,
                train_val_targets,
                moe_config,
                training_config,
                device,
                run_paths,
                config.training.k_folds,
                config.random_state,
                train_val_static,
            )
        else:
            LOGGER.warning("Skipping %d-fold cross validation: only %d samples available", config.training.k_folds, train_val_targets.shape[0])

    # Calculate static dimension
    static_dim = 0
    if train_static is not None:
        static_dim = train_static.shape[-1]

    if train_predictor:
        LOGGER.info("Training Transformer MoE")
        print("PIPELINE Training predictor...")
        model = TransformerMoERegressor(
            input_dim=train_features.shape[-1],
            config=moe_config,
            quantiles=config.training.quantiles,
            static_dim=static_dim,
        ).to(device)
    else:
        if predictor_ckpt is None or not Path(predictor_ckpt).exists():
            raise FileNotFoundError("Predictor checkpoint not found. Train first or set predictor.ckpt in config.")
        print("PIPELINE Loading predictor from ckpt")
        model, training_config, moe_config = load_predictor(
            Path(predictor_ckpt),
            input_dim=train_features.shape[-1],
            static_dim=static_dim
        )
        model = model.to(device)

    train_loader = DataLoader(SequenceDataset(train_features, y_train, train_static), batch_size=training_config.batch_size, shuffle=True)
    val_loader   = DataLoader(SequenceDataset(val_features,   y_val,   val_static),   batch_size=training_config.batch_size, shuffle=False)
    test_loader  = DataLoader(SequenceDataset(test_features,  y_test,  test_static),  batch_size=training_config.batch_size, shuffle=False)

    metrics: Dict[str, float] = {}
    quantile_predictions = None
    y_pred = None
    y_true_plot = None

    if train_predictor:
        trainer = RegressionTrainer(model, training_config, device)
        history = trainer.fit(train_loader, val_loader)
        save_predictor(model, training_config, moe_config, predictor_ckpt)
        predictor_mode = "trained"

        if run_eval:
            predictions = trainer.predict(test_loader)
            y_pred_tf = predictions["point"].reshape(-1)

            if use_orig:
                y_true_eval = np.asarray(orig_test, dtype=float)
                y_pred_eval = np.asarray(np.expm1(y_pred_tf) if target_name == "log1p" else y_pred_tf, dtype=float)
            else:
                y_true_eval = np.asarray(y_test, dtype=float)
                y_pred_eval = np.asarray(y_pred_tf, dtype=float)

            metrics = compute_regression_metrics(y_true_eval, y_pred_eval)
            LOGGER.info("Test metrics (%s scale): %s", scale_label, metrics)
            _save_metrics(metrics, run_paths.reports, scale_label)

            # set for plots
            y_pred = y_pred_eval
            y_true_plot = y_true_eval

            if predictions.get("quantiles") is not None:
                quantile_predictions = np.asarray(
                    np.expm1(predictions["quantiles"]) if (target_name == "log1p" and use_orig) else predictions["quantiles"],
                    dtype=float,
                )
    else:
        predictor_mode = "loaded"
        history = type("_H", (), {"epochs": []})()
        if run_eval:
            model.eval()
            point_preds: List[np.ndarray] = []
            q_preds: List[np.ndarray] = []
            with torch.no_grad():
                for sequences, target, static_batch in test_loader:
                    sequences = sequences.to(device)
                    static_batch = static_batch.to(device) if isinstance(static_batch, torch.Tensor) else None
                    output = model(sequences, static=static_batch)
                    point_preds.append(output.point.detach().cpu().numpy())
                    if output.quantiles is not None:
                        q_preds.append(output.quantiles.detach().cpu().numpy())
            if point_preds:
                y_pred_tf = np.concatenate(point_preds, axis=0).reshape(-1)

                if use_orig:
                    y_true_eval = np.asarray(orig_test, dtype=float)
                    y_pred_eval = np.asarray(np.expm1(y_pred_tf) if target_name == "log1p" else y_pred_tf, dtype=float)
                else:
                    y_true_eval = np.asarray(y_test, dtype=float)
                    y_pred_eval = np.asarray(y_pred_tf, dtype=float)

                metrics = compute_regression_metrics(y_true_eval, y_pred_eval)
                LOGGER.info("Test metrics (%s scale): %s", scale_label, metrics)
                _save_metrics(metrics, run_paths.reports, scale_label)

                y_pred = y_pred_eval
                y_true_plot = y_true_eval

            if q_preds:
                q_concat = np.concatenate(q_preds, axis=0)
                quantile_predictions = np.asarray(
                    np.expm1(q_concat) if (target_name == "log1p" and use_orig) else q_concat,
                    dtype=float,
                )

    # ----------------------------
    # Persist checkpoints of this run
    # ----------------------------
    torch.save(
        {"state_dict": model.state_dict(), "config": dataclasses.asdict(moe_config), "training": dataclasses.asdict(training_config)},
        run_paths.artifacts / "checkpoints.pt",
    )
    torch.save({"model_state": csdi_imputer.model.state_dict()}, run_paths.artifacts / "csdi_imputer.pt")

    # ----------------------------
    # Plots
    # ----------------------------
    if train_predictor and getattr(history, "epochs", []):
        plot_learning_curves(history, run_paths.plots / "learning_curves.png")
    if run_eval and y_pred is not None and y_true_plot is not None:
        plot_parity(y_true_plot, y_pred, run_paths.plots / "parity.png")
        plot_residual_histogram(y_true_plot, y_pred, run_paths.plots / "residuals.png")

    # ----------------------------
    # SHAP and Counterfactuals
    # ----------------------------
    gating_summary = {}
    shap_top_features: List[str] = []
    if getattr(history, "epochs", []):
        final_routing = history.epochs[-1].routing
        gating_summary = {"layers": final_routing}
        loads = [np.asarray(layer["load"]) for layer in final_routing if layer["load"]]
        if loads:
            mean_load = np.mean(loads, axis=0)
            plot_expert_usage_bar(mean_load.tolist(), run_paths.plots / "expert_usage.png")
        time_maps = [np.asarray(layer.get("time_distribution")) for layer in final_routing if layer.get("time_distribution") is not None]
        if time_maps:
            mean_time_map = np.mean(time_maps, axis=0)
            plot_expert_time_heatmap(mean_time_map, run_paths.plots / "expert_time_heatmap.png")
        with open(run_paths.reports / "moe_routing.json", "w", encoding="utf-8") as f:
            json.dump(gating_summary, f, indent=2)

    if run_eval and config.training.quantiles and quantile_predictions is not None and y_true_plot is not None:
        q_real = quantile_predictions
        quantile_levels = np.asarray(config.training.quantiles)
        coverage = [float(np.mean(y_true_plot <= q_real[:, idx])) for idx in range(len(quantile_levels))]
        pd.DataFrame({"quantile": quantile_levels, "coverage": coverage}).to_csv(run_paths.reports / "quantile_calibration.csv", index=False)
        plot_calibration(quantile_levels, np.asarray(coverage), run_paths.plots / "calibration.png")

    shap_force_paths: List[str] = []
    counterfactual_records: List[Dict[str, str]] = []

    if run_explain or run_counterfactuals:
        model.eval()
        dynamic_names    = list(train_batch.feature_names)
        static_num_names = [] if train_batch.static_numeric_names is None else list(train_batch.static_numeric_names)
        static_cat_names = static_cat_feature_names or []

        seq_len = test_seq_scaled.shape[1]
        n_dyn   = len(dynamic_names)

        X_full = test_features.astype(np.float32)
        N, T, F_total = X_full.shape
        assert T == seq_len

        if hasattr(model, "input_proj") and hasattr(model.input_proj, "in_features"):
            expect = int(model.input_proj.in_features)
            got = int(X_full.shape[2])
            if expect != got:
                raise ValueError(f"Model expects {expect} features per timestep, but data has {got}.")

        # X_full shape (N, T, F_total) where F_total = 2*n_dyn (orig + uncertainty channels).
        # After reshape to (N, T*F_total) the column order is:
        #   [orig_t00, unc_t00, orig_t01, unc_t01, ...]  (interleaved per timestep)
        # flat_feature_names must match this exact layout.
        flat_feature_names = []
        for t in range(seq_len):
            for name in dynamic_names:
                flat_feature_names.append(f"{name}_t{t:02d}")
            for name in dynamic_names:
                flat_feature_names.append(f"{name}_unc_t{t:02d}")

        X_shap_full = X_full.reshape(N, seq_len * F_total)

        shap_values, shap_sample, flat_feature_names, explainer = compute_shap_values(
            model=model,
            sequences=X_shap_full,
            feature_names=flat_feature_names,
            device=device,
            flattened=True,
            seq_len=seq_len,
            bg_size=64,
            explain_size=64,
            nsamples=200,
            l1_reg="num_features(10)",
            static=test_static,
        )

        # Extract dynamic-only SHAP values (first n_dyn columns per timestep block)
        dynamic_indices = [t * F_total + j for t in range(seq_len) for j in range(n_dyn)]
        dyn_sv = shap_values[:, dynamic_indices]  # (n_explain, T*n_dyn)

        shap_top_features = save_shap_bar(
            shap_values, flat_feature_names, run_paths.plots / "shap_bar.png",
            top_k=config.profiling.top_k_features
        )
        save_shap_beeswarm(shap_values, shap_sample, flat_feature_names, run_paths.plots / "shap_beeswarm.png")
        shap_force_paths = save_shap_force_plots(explainer, shap_values, shap_sample, flat_feature_names, run_paths.plots, max_plots=10)

        pd.DataFrame({"feature": flat_feature_names, "mean_abs_shap": np.mean(np.abs(shap_values), axis=0)}).to_csv(
            run_paths.reports / "shap_global.csv", index=False
        )
        with open(run_paths.reports / "shap_top_features.json", "w", encoding="utf-8") as f:
            json.dump(shap_top_features, f, indent=2)
        
        top_dyn_agg = save_shap_feature_bar_aggregated(
            dyn_sv,
            dynamic_names,
            seq_len,
            run_paths.plots / "shap_feature_bar_aggregated.png",
            top_k=config.profiling.top_k_features,
        )
        
        save_shap_time_heatmap_strict(
            dyn_sv,
            dynamic_names,
            seq_len,
            run_paths.plots / "shap_time_heatmap_strict.png",
        )
        
        save_shap_bubble_grid(
            dyn_sv,
            dynamic_names,
            seq_len,
            run_paths.plots / "shap_time_bubble_grid.png",
        )
        
        with open(run_paths.reports / "shap_top_features_aggregated.json", "w", encoding="utf-8") as f:
            json.dump(top_dyn_agg, f, indent=2)


        dynamic_flat_names = [f"{name}_t{t:02d}" for t in range(seq_len) for name in dynamic_names]
        mean_abs_dyn = np.mean(np.abs(dyn_sv), axis=0)
        top_k_cf = min(config.profiling.top_k_features, len(dynamic_flat_names))
        top_dyn_idx = np.argsort(mean_abs_dyn)[::-1][:top_k_cf]
        dynamic_tokens = [dynamic_flat_names[i] for i in top_dyn_idx]

        if run_counterfactuals and scalers.get("sequence") is not None and dynamic_tokens:
            test_imputed_mm = np.load(run_paths.artifacts / "imputed_test.npy", mmap_mode="r")
            records = generate_counterfactuals_for_features(
                model, csdi_imputer,
                test_imputed_mm, test_seq_scaled_for_cfx, test_static_scaled, test_static_cat,
                test_batch.masks, dynamic_names, feature_bounds, dynamic_tokens,
                scalers["sequence"], lambda dyn, num, cat: _assemble_inputs(dyn, num, cat),
                device, run_paths.counterfactuals, run_paths.plots,
                samples_per_feature=min(config.profiling.top_k_features, 5),
                grid_points=5,
                csdi_scaler=None,
                uncertainty_sequences=std_test_n,
                inverse_target_fn=inv,
            )
            counterfactual_records = [{"csv": c, "plot": p} for c, p in records]
            with open(run_paths.reports / "counterfactuals.json", "w", encoding="utf-8") as f:
                json.dump(counterfactual_records, f, indent=2)
            del test_imputed_mm

    # ----------------------------
    # Model card and summary
    # ----------------------------
    N_tr = train_batch.sequences.shape[0]
    N_vl = val_batch.sequences.shape[0]
    N_ts = test_batch.sequences.shape[0]
    _seq_len = train_batch.sequences.shape[1]
    _n_dyn   = train_batch.sequences.shape[2]
    data_stats = {
        "N patients (train/val/test)": f"{N_tr} / {N_vl} / {N_ts}",
        "Sequence length": _seq_len,
        "Dynamic features": _n_dyn,
        "Static numeric features": len(train_batch.static_numeric_names or []),
    }
    _save_model_card(
        run_paths.reports, dataset_key, metrics,
        imputation_metrics, config, shap_top_features, scale_label,
        data_stats=data_stats,
    )

    summary = {
        "run_root": str(run_paths.root),
        "metrics": metrics,
        "log_file": str(log_path),
        "artifacts": {name: str(path) for name, path in run_paths.as_dict().items()},
        "shap_top_features": shap_top_features,
        "counterfactuals": counterfactual_records,
        "csdi_mode": csdi_mode,
        "predictor_mode": predictor_mode,
    }
    if cv_reports:
        summary["cross_validation"] = {key: str(value) for key, value in cv_reports.items()}
    return summary
