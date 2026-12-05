from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.csdi import CSDIImputer

# ---------------------------------------------------------------------------
# Clinical display metadata
# ---------------------------------------------------------------------------
_FEATURE_META: Dict[str, Tuple[str, str]] = {
    "heartrate":  ("Heart Rate",             "bpm"),
    "tempc":      ("Body Temperature",       "°C"),
    "glucose":    ("Blood Glucose",          "mg/dL"),
    "hemoglobin": ("Hemoglobin",             "g/dL"),
    "potassium":  ("Potassium",              "mEq/L"),
    "sodium":     ("Sodium",                 "mEq/L"),
    "sysbp":      ("Systolic BP",            "mmHg"),
    "diasbp":     ("Diastolic BP",           "mmHg"),
    "meanbp":     ("Mean Arterial Pressure", "mmHg"),
    "resprate":   ("Respiratory Rate",       "breaths/min"),
    "spo2":       ("SpO\u2082",              "%"),
}

# Wong (2011) colorblind-safe palette
_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
_MARKERS = ["o", "s", "D", "^", "v", "P", "X"]

_RC = {
    "font.family":       "sans-serif",
    "font.size":         10,
    "axes.titlesize":    12,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "legend.framealpha": 0.9,
    "legend.edgecolor":  "0.8",
}

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_feature_token(token: str) -> Tuple[str, Optional[int]]:
    if "_t" not in token:
        return token, None
    base, time = token.rsplit("_t", 1)
    try:
        return base, int(time)
    except ValueError:
        return base, None


def _to_scaled(seq_scaler, sequence: np.ndarray) -> np.ndarray:
    seq_len, feature_dim = sequence.shape
    flat = (sequence.reshape(seq_len * feature_dim, 1)
            if feature_dim == 1 else sequence.reshape(seq_len, feature_dim))
    return seq_scaler.transform(flat).reshape(seq_len, feature_dim)


def _plot_counterfactual(
    df: pd.DataFrame,
    base_feature: str,
    time_idx: int,
    plot_path: Path,
    inverse_target_fn: Optional[Callable] = None,
) -> None:
    """Publication-quality counterfactual sensitivity plot.

    Per-patient lines (colorblind palette, distinct markers) with × baseline
    markers.  The shaded band shows model prediction uncertainty:
    - q0.1–q0.9 prediction interval (population mean) when the model was
      trained with quantile heads, otherwise ±1 SD across patients.
    A methodological caption is rendered below the axes.
    """
    display_name, unit = _FEATURE_META.get(base_feature, (base_feature, ""))
    xlabel = f"{display_name} ({unit})" if unit else display_name

    df = df.copy()

    # --- inverse-transform all prediction columns to original LOS units ---
    pred_cols = ["prediction", "baseline_prediction"]
    q_cols    = ["prediction_q10", "prediction_q90",
                 "baseline_q10",   "baseline_q90"]
    if inverse_target_fn is not None:
        for col in pred_cols:
            if col in df.columns:
                df[col] = inverse_target_fn(df[col].values)
        for col in q_cols:
            if col in df.columns and df[col].notna().any():
                df[col] = inverse_target_fn(df[col].values)

    has_quantiles = (
        "prediction_q10" in df.columns
        and "prediction_q90" in df.columns
        and df["prediction_q10"].notna().any()
    )

    patients  = sorted(df["patient_index"].unique())
    pid_label = {pid: f"Patient {i + 1}" for i, pid in enumerate(patients)}

    # --- population-level summary per grid value ---
    agg: Dict[str, str] = {"prediction": "mean"}
    if has_quantiles:
        agg["prediction_q10"] = "mean"
        agg["prediction_q90"] = "mean"
    else:
        agg["prediction"] = ["mean", "std"]   # type: ignore[assignment]

    if has_quantiles:
        pop = (
            df.groupby("value")[["prediction", "prediction_q10", "prediction_q90"]]
            .mean()
            .reset_index()
            .sort_values("value")
        )
        pop_lo = pop["prediction_q10"].values
        pop_hi = pop["prediction_q90"].values
        band_label = "Mean q0.1–q0.9 interval"
    else:
        pop = (
            df.groupby("value")["prediction"]
            .agg(mean="mean", std="std")
            .reset_index()
            .sort_values("value")
        )
        sd = pop["std"].fillna(0).values
        pop_lo = pop["mean"].values - sd
        pop_hi = pop["mean"].values + sd
        band_label = "±1 SD (patients)"

    # --- build figure with room for caption ---
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(5.5, 4.3))

        # per-patient lines + baseline × marker
        for i, pid in enumerate(patients):
            g      = df[df["patient_index"] == pid].sort_values("value")
            color  = _PALETTE[i % len(_PALETTE)]
            marker = _MARKERS[i % len(_MARKERS)]
            ax.plot(g["value"], g["prediction"],
                    color=color, marker=marker,
                    markersize=5, linewidth=1.4,
                    label=pid_label[pid])
            bv = g["baseline_value"].iloc[0]
            bp = g["baseline_prediction"].iloc[0]
            ax.scatter([bv], [bp], color=color, marker="x",
                       s=55, linewidths=2.0, zorder=6)

        # population mean + uncertainty band
        pop_x = pop["value"].values
        pop_mean = pop["mean"].values if "mean" in pop.columns else pop["prediction"].values
        ax.fill_between(pop_x, pop_lo, pop_hi,
                        color="black", alpha=0.10,
                        label=band_label, zorder=3)
        ax.plot(pop_x, pop_mean,
                color="black", linewidth=2.2,
                label="Population mean", zorder=4)

        ax.set_xlabel(f"{xlabel}, Hour {time_idx:02d}")
        ax.set_ylabel("Predicted LOS (days)")
        ax.set_title(
            f"Predicted LOS vs. {display_name} at Hour {time_idx:02d}"
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.65)
        ax.legend(loc="best")

        # --- methodological caption ---
        if has_quantiles:
            band_desc = "Shaded band: population-mean q0.1–q0.9 prediction interval."
        else:
            band_desc = "Shaded band: ±1 SD across patients (model quantiles unavailable)."
        caption = textwrap.fill(
            f"× Baseline: patient's observed {display_name} at Hour {time_idx:02d}. "
            f"Perturbed feature: {display_name}. "
            "All other features held at each patient's observed values; "
            f"unobserved timepoints re-imputed via CSDI. {band_desc}",
            width=110,
        )
        fig.tight_layout(rect=[0, 0.13, 1, 1])
        fig.text(0.5, 0.02, caption,
                 ha="center", va="bottom",
                 fontsize=7, color="0.40", style="italic",
                 transform=fig.transFigure)

        fig.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_counterfactuals_for_features(
    model: torch.nn.Module,
    imputer: CSDIImputer,
    original_sequences: np.ndarray,
    scaled_sequences: np.ndarray,
    static_numeric: Optional[np.ndarray],
    static_categorical: Optional[np.ndarray],
    observation_masks: np.ndarray,
    dynamic_feature_names: List[str],
    feature_bounds: Dict[str, Tuple[float, float]],
    top_features: Sequence[str],
    seq_scaler,
    assemble_fn,
    device: torch.device,
    output_dir: Path,
    plot_dir: Path,
    samples_per_feature: int = 5,
    grid_points: int = 5,
    clinical_min: float = 0.0,
    csdi_scaler=None,
    uncertainty_sequences: Optional[np.ndarray] = None,
    inverse_target_fn: Optional[Callable] = None,
) -> List[Tuple[str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    n_samples, seq_len, feat_dim = original_sequences.shape
    feature_index   = {name: idx for idx, name in enumerate(dynamic_feature_names)}
    sample_indices  = np.linspace(0, n_samples - 1,
                                  min(samples_per_feature, n_samples), dtype=int)
    results: List[Tuple[str, str]] = []

    for token in top_features:
        base_feature, time_idx = _parse_feature_token(token)
        if time_idx is None or base_feature not in feature_index:
            continue
        feat_idx = feature_index[base_feature]
        bounds   = feature_bounds.get(
            base_feature,
            (clinical_min, float(original_sequences[:, :, feat_idx].max())),
        )
        lower, upper = bounds
        if np.isnan(lower) or np.isnan(upper):
            continue
        grid    = np.linspace(lower, upper, grid_points)
        records = []

        for sample_id in sample_indices:
            base_sequence  = original_sequences[sample_id].copy()
            base_mask      = observation_masks[sample_id].copy().astype(np.float32)
            baseline_value = base_sequence[time_idx, feat_idx]

            unc_block = (
                uncertainty_sequences[sample_id:sample_id + 1]
                if uncertainty_sequences is not None
                else np.zeros((1, seq_len, feat_dim), dtype=np.float32)
            )

            # --- baseline prediction ---
            dyn_aug = np.concatenate(
                [scaled_sequences[sample_id:sample_id + 1], unc_block], axis=-1
            )
            bl_dyn, bl_sta = assemble_fn(
                dyn_aug,
                None if static_numeric    is None else static_numeric[sample_id:sample_id + 1],
                None if static_categorical is None else static_categorical[sample_id:sample_id + 1],
            )
            with torch.no_grad():
                bl_dyn_t = torch.tensor(bl_dyn, dtype=torch.float32, device=device)
                bl_sta_t = (torch.tensor(bl_sta, dtype=torch.float32, device=device)
                            if bl_sta is not None else None)
                bl_out      = model(bl_dyn_t, static=bl_sta_t)
                baseline_pred = float(bl_out.point.cpu().numpy()[0])
                baseline_q10  = (float(bl_out.quantiles[0, 0].cpu())
                                 if bl_out.quantiles is not None else None)
                baseline_q90  = (float(bl_out.quantiles[0, -1].cpu())
                                 if bl_out.quantiles is not None else None)

            # --- perturbed predictions across grid ---
            for value in grid:
                clipped = float(max(clinical_min, np.clip(value, lower, upper)))
                scenario_sequence              = base_sequence.copy()
                scenario_sequence[time_idx, feat_idx] = clipped
                scenario_mask                  = base_mask.copy()
                scenario_mask[time_idx, feat_idx] = 1.0

                if csdi_scaler is not None:
                    scenario_z = (scenario_sequence - csdi_scaler.mean) / csdi_scaler.std
                    scenario_z[scenario_mask == 0] = 0.0
                else:
                    scenario_z = scenario_sequence

                cond        = scenario_z * scenario_mask
                base_t      = torch.tensor(scenario_z[None], dtype=torch.float32, device=imputer.device)
                cond_t      = torch.tensor(cond[None],       dtype=torch.float32, device=imputer.device)
                mask_t      = torch.tensor(scenario_mask[None], dtype=torch.float32, device=imputer.device)
                sampled     = imputer.sample(base_t, cond_t, mask_t, num_samples=5).cpu().numpy()[0]
                completed   = cond + (1.0 - scenario_mask) * sampled
                if csdi_scaler is not None:
                    completed = csdi_scaler.inverse_transform(completed[None])[0]

                dyn_scaled  = _to_scaled(seq_scaler, completed)[None]
                dyn_aug     = np.concatenate([dyn_scaled, unc_block], axis=-1)
                num_block   = None if static_numeric    is None else static_numeric[sample_id:sample_id + 1]
                cat_block   = None if static_categorical is None else static_categorical[sample_id:sample_id + 1]
                inp_dyn, inp_sta = assemble_fn(dyn_aug, num_block, cat_block)

                with torch.no_grad():
                    inp_dyn_t = torch.tensor(inp_dyn, dtype=torch.float32, device=device)
                    inp_sta_t = (torch.tensor(inp_sta, dtype=torch.float32, device=device)
                                 if inp_sta is not None else None)
                    cfx_out    = model(inp_dyn_t, static=inp_sta_t)
                    prediction = float(cfx_out.point.cpu().numpy()[0])
                    pred_q10   = (float(cfx_out.quantiles[0, 0].cpu())
                                  if cfx_out.quantiles is not None else None)
                    pred_q90   = (float(cfx_out.quantiles[0, -1].cpu())
                                  if cfx_out.quantiles is not None else None)

                records.append({
                    "feature":            base_feature,
                    "time_index":         int(time_idx),
                    "patient_index":      int(sample_id),
                    "value":              clipped,
                    "prediction":         prediction,
                    "prediction_q10":     pred_q10,
                    "prediction_q90":     pred_q90,
                    "delta_prediction":   prediction - baseline_pred,
                    "baseline_prediction": baseline_pred,
                    "baseline_q10":       baseline_q10,
                    "baseline_q90":       baseline_q90,
                    "baseline_value":     float(baseline_value),
                })

        if not records:
            continue

        df       = pd.DataFrame(records)
        csv_path = output_dir / f"cfx_{base_feature}_t{time_idx:02d}.csv"
        df.to_csv(csv_path, index=False)

        plot_path = plot_dir / f"cfx_{base_feature}_t{time_idx:02d}.png"
        _plot_counterfactual(df, base_feature, time_idx, plot_path, inverse_target_fn)

        results.append((str(csv_path), str(plot_path)))

    return results
