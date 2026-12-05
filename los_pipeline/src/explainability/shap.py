from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import os
from typing import Any

# ----------------- helpers -----------------
def _ensure_dir(p: str | os.PathLike) -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def _require_shap():
    try:
        import shap  # type: ignore
        return shap
    except Exception as e:
        raise ImportError(
            "SHAP is required. Install with `pip install shap`."
        ) from e

# ----------------- API (matches pipeline) -----------------
def _flatten_feature_names(feature_names: Sequence[str], seq_len: int) -> List[str]:
    flat_names = []
    for t in range(seq_len):
        for feature in feature_names:
            flat_names.append(f"{feature}_t{t:02d}")
    return flat_names

def compute_shap_values(
    model: Any,
    sequences: np.ndarray,
    feature_names: Sequence[str],
    device: Any,
    *,
    flattened: bool = False,
    bg_size: int = 200,                  # background samples
    explain_size: int = 200,             # rows to explain / plot
    nsamples: int | str = "auto",        # SHAP sampling budget
    l1_reg: Any = "aic",
    seq_len: int | None = None,
    static: np.ndarray | None = None,    # <<< static features (N, S)
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray, List[str], Any]:
    shap = _require_shap() 
    model.eval()
    
    arr = np.asarray(sequences)
    if arr.ndim == 3:
        N, T, F = arr.shape
        flat = arr.reshape(N, T * F)
        _reshape_back = lambda x: x.reshape(x.shape[0], T, F)
    elif arr.ndim == 2:
        if seq_len is None:
            raise ValueError("compute_shap_values: seq_len is required when sequences is 2D.")
        N, D = arr.shape
        if D % seq_len != 0:
            raise ValueError(f"compute_shap_values: D={D} is not divisible by seq_len={seq_len}.")
        T = seq_len
        F = D // T
        flat = arr
        _reshape_back = lambda x: x.reshape(x.shape[0], T, F)
    else:
        raise ValueError(f"compute_shap_values: expected 2D or 3D, got shape {arr.shape}")
        
    # N, T, F = sequences.shape
    # flat = sequences.reshape(N, T * F)

    rng = np.random.default_rng(42)
    n_bg = min(bg_size, N)
    n_ex = min(explain_size, N)
    # Ensure disjoint background and explain sets to avoid SHAP bias
    if n_bg + n_ex <= N:
        all_idx = rng.choice(N, size=n_bg + n_ex, replace=False)
        bg_idx = all_idx[:n_bg]
        ex_idx = all_idx[n_bg:]
    else:
        # Not enough samples for full disjointness — allow overlap as fallback
        bg_idx = rng.choice(N, size=n_bg, replace=False)
        ex_idx = rng.choice(N, size=n_ex, replace=False)
    
    background = np.ascontiguousarray(flat[bg_idx], dtype=np.float32)
    X_explain  = np.ascontiguousarray(flat[ex_idx], dtype=np.float32)

    # Prepare static features if provided (use mean of background static as context)
    static_tensor: torch.Tensor | None = None
    if static is not None:
        # Use mean of background static features as a fixed context
        static_bg_mean = static[bg_idx].mean(axis=0, keepdims=True).astype(np.float32)
        static_tensor = torch.tensor(static_bg_mean, dtype=torch.float32, device=device)

    def _predict_fn(x: np.ndarray) -> np.ndarray:
        xt = torch.tensor(x.reshape(x.shape[0], T, F), dtype=torch.float32, device=device)
        # Expand static features to match batch size
        st = None
        if static_tensor is not None:
            st = static_tensor.expand(xt.shape[0], -1)
        with torch.no_grad():
            out = model(xt, static=st)
            y = out.point if hasattr(out, "point") else out
            return y.detach().cpu().numpy().reshape(-1)

    explainer = shap.KernelExplainer(_predict_fn, background)
    shap_values = explainer.shap_values(X_explain, nsamples=nsamples, l1_reg=l1_reg, **kwargs)
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3 and shap_values.shape[0] == 1:
        shap_values = shap_values[0]  # -> (n_ex, T*F)

    shap_sample = X_explain

    if flattened:
        flat_feature_names = list(feature_names)
    else:
        flat_feature_names = [f"{name}_t{t:02d}" for t in range(T) for name in feature_names]
    return shap_values, shap_sample, flat_feature_names, explainer

def save_shap_bar(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    out_path: str | os.PathLike,
    top_k: int = 30,
) -> List[str]:

    out_path = _ensure_dir(out_path)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    idx = np.argsort(mean_abs)[::-1][:top_k]
    vals = mean_abs[idx]
    names = [feature_names[i] for i in idx]

    plt.figure(figsize=(10, max(4, 0.45 * len(names))))
    plt.barh(range(len(names)), vals[::-1])
    plt.yticks(range(len(names)), names[::-1])
    plt.xlabel("Mean |SHAP|")
    plt.title("Global Feature Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

    return names

def save_shap_beeswarm(
    shap_values: np.ndarray,
    shap_sample: np.ndarray,
    feature_names: Sequence[str],
    out_path: str | os.PathLike,
) -> None:
    shap = _require_shap()

    out_path = _ensure_dir(out_path)
    plt.figure(figsize=(12, 6))
    shap.summary_plot(shap_values, shap_sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

def save_shap_time_heatmap(
    shap_values_2d: np.ndarray,     # (n_samples, seq_len * n_dyn)
    dynamic_names: Sequence[str],
    seq_len: int,
    out_path: str | os.PathLike,
) -> None:

    out_path = _ensure_dir(out_path)
    n_total = shap_values_2d.shape[1]
    n_dyn = len(dynamic_names)
    assert n_total == seq_len * n_dyn, f"Expected {seq_len*n_dyn} features, got {n_total}"

    sv = np.abs(shap_values_2d).mean(axis=0).reshape(seq_len, n_dyn)  # (T, F) mean |SHAP|
    # normalize per feature for contrast
    sv = (sv - sv.mean(axis=0, keepdims=True)) / (sv.std(axis=0, keepdims=True) + 1e-8)

    plt.figure(figsize=(12, 4))
    plt.imshow(sv.T, aspect="auto", interpolation="nearest")
    plt.colorbar(label="Normalized |SHAP|")
    plt.yticks(range(n_dyn), list(dynamic_names))
    plt.xlabel("Time index")
    plt.ylabel("Dynamic feature")
    plt.title("Temporal SHAP Heatmap")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

def save_shap_force_plots(
    explainer: Any,
    shap_values: np.ndarray,
    shap_sample: np.ndarray,
    feature_names: Sequence[str],
    out_dir: str | os.PathLike,
    max_plots: int = 10,
) -> List[str]:
    shap = _require_shap()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        base_val = float(getattr(explainer, "expected_value", 0.0))
    except Exception:
        ev = getattr(explainer, "expected_value", 0.0)
        base_val = float(np.asarray(ev).mean())

    n = min(max_plots, shap_sample.shape[0])
    saved: List[str] = []
    for i in range(n):
        plt.figure(figsize=(10, 2.5))
        shap.force_plot(
            base_val,
            shap_values[i],
            shap_sample[i],
            feature_names=feature_names,
            matplotlib=True,
            show=False,
        )
        path = out_dir / f"shap_force_{i:02d}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        saved.append(str(path))
    return saved

def save_shap_feature_bar_aggregated(
    shap_values_2d: np.ndarray,      # (n_samples, seq_len * n_total_features_in_each_timestep)
    base_feature_names: Sequence[str],# feature order within one timestep, e.g. ["heartrate", "tempc", ...]
    seq_len: int,
    out_path: str | os.PathLike,
    top_k: int = 30,
) -> List[str]:
    """
    Sum |SHAP| over time to one value per feature and draw a bar chart.
    Return the top_k feature names by importance.
    """
    out_path = _ensure_dir(out_path)
    n_total = shap_values_2d.shape[1]
    F = len(base_feature_names)
    assert n_total == seq_len * F, f"Expected {seq_len*F}, got {n_total}"

    # (N, T*F) -> (N, T, F) -> mean abs shap per (T,F)
    sv = np.abs(shap_values_2d).mean(axis=0).reshape(seq_len, F)
    agg = sv.mean(axis=0)

    idx = np.argsort(agg)[::-1][:top_k]
    names = [base_feature_names[i] for i in idx]
    vals  = agg[idx]

    plt.figure(figsize=(10, max(4, 0.45*len(names))))
    plt.barh(range(len(names)), vals[::-1])
    plt.yticks(range(len(names)), names[::-1])
    plt.xlabel("Mean |SHAP| aggregated over time")
    plt.title("Global Feature Importance (time-agnostic)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    return names

def save_shap_time_heatmap_strict(
    shap_values_2d: np.ndarray,     # (N, T*F_dyn)
    dynamic_names: Sequence[str],
    seq_len: int,
    out_path: str | os.PathLike,
) -> None:
    out_path = _ensure_dir(out_path)
    NTF = shap_values_2d.shape[1]
    F = len(dynamic_names)
    assert NTF == seq_len * F, f"Expected {seq_len*F}, got {NTF}"

    sv = np.abs(shap_values_2d).mean(axis=0).reshape(seq_len, F)  # (T,F)
    # normalize per-feature
    sv = (sv - sv.mean(axis=0, keepdims=True)) / (sv.std(axis=0, keepdims=True) + 1e-8)

    plt.figure(figsize=(12, 4))
    im = plt.imshow(sv.T, aspect="auto", interpolation="nearest")
    plt.colorbar(im, label="Normalized |SHAP|")
    plt.yticks(range(F), list(dynamic_names))
    plt.xlabel("Time index")
    plt.ylabel("Dynamic feature")
    plt.title("Temporal SHAP Heatmap")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

def save_shap_bubble_grid(
    shap_values_2d: np.ndarray,      # (N, T*F_dyn)
    dynamic_names: Sequence[str],
    seq_len: int,
    out_path: str | os.PathLike,
    size_const: float = 120.0,
) -> None:
    """
    Draw a (time, feature) grid scatter with colour encoding importance.
    """
    out_path = _ensure_dir(out_path)
    NTF = shap_values_2d.shape[1]
    F = len(dynamic_names)
    assert NTF == seq_len * F, f"Expected {seq_len*F}, got {NTF}"

    sv = np.abs(shap_values_2d).mean(axis=0).reshape(seq_len, F)  # (T,F)
    sv_norm = (sv - sv.min()) / (sv.max() - sv.min() + 1e-12)

    xs, ys, cs = [], [], []
    for t in range(seq_len):
        for f_idx in range(F):
            xs.append(t)
            ys.append(f_idx)
            cs.append(sv_norm[t, f_idx])
    xs = np.array(xs)
    ys = np.array(ys)
    cs = np.array(cs)

    plt.figure(figsize=(max(10, seq_len*0.45), max(4, F*0.35)))
    sc = plt.scatter(xs, ys, c=cs, s=size_const, cmap="viridis", edgecolors="none")
    plt.colorbar(sc, label="Normalized |SHAP|")
    plt.yticks(range(F), list(dynamic_names))
    plt.xlabel("Time index")
    plt.ylabel("Dynamic feature")
    plt.title("Temporal SHAP Bubble Grid")
    plt.grid(True, which="both", axis="both", linestyle=":", alpha=0.3)
    for t in range(seq_len):
        plt.axvline(t, color="lightgray", linewidth=0.3, alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
