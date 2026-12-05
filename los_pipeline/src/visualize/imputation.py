# src/visualize/imputation.py
from __future__ import annotations
from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

try:
    import umap  # type: ignore
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

def _flatten_seq(x: np.ndarray) -> np.ndarray:
    # x: (N, T, C) -> (N, T*C)
    n, t, c = x.shape
    return x.reshape(n, t * c).astype(np.float32)

def _safe_std(x: np.ndarray, axis=None) -> np.ndarray:
    return np.sqrt(np.maximum(1e-12, np.var(x, axis=axis)))

def make_embedding(
    X: np.ndarray,
    method: Literal["pca","tsne","umap"] = "tsne",
    pca_n: int = 50,
    random_state: int = 42,
    perplexity: float = 30.0,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (Z2, Zpca) where:
      - Zpca = PCA reduction (first stage)
      - Z2   = final 2-D embedding with the chosen method
    """
    Xp = _flatten_seq(X)
    mu = np.nanmean(Xp, axis=0)
    sd = _safe_std(Xp, axis=0)
    Xp = (Xp - mu) / sd

    pca = PCA(n_components=min(pca_n, Xp.shape[1]), random_state=random_state)
    Zpca = pca.fit_transform(Xp)

    if method == "pca":
        return Zpca[:, :2], Zpca

    if method == "tsne":
        tsne = TSNE(
            n_components=2,
            learning_rate="auto",
            perplexity=min(perplexity, max(5.0, X.shape[0] * 0.01)),
            metric="euclidean",
            random_state=random_state,
            init="pca",
            n_iter=1000,
            verbose=0,
        )
        Z2 = tsne.fit_transform(Zpca)
        return Z2, Zpca

    if method == "umap":
        if not HAS_UMAP:
            raise RuntimeError("[INFO] see details in the data")
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=2,
            metric="euclidean",
            random_state=random_state,
        )
        Z2 = reducer.fit_transform(Zpca)
        return Z2, Zpca

    raise ValueError("unexpected input or numeric problem (details omitted)")

def plot_embedding(
    Z2: np.ndarray,
    save_path: Path,
    title: str,
    color: Optional[np.ndarray] = None,
    cmap: str = "viridis",
    s: int = 6,
    alpha: float = 0.8,
):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 6))
    if color is None:
        plt.scatter(Z2[:, 0], Z2[:, 1], s=s, alpha=alpha)
    else:
        sc = plt.scatter(Z2[:, 0], Z2[:, 1], c=color, s=s, alpha=alpha, cmap=cmap)
        cbar = plt.colorbar(sc, shrink=0.8)
        cbar.set_label("color")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()

def save_embedding_csv(
    Z2: np.ndarray,
    save_path: Path,
    extra_cols: Optional[dict] = None,
):
    df = pd.DataFrame({"x": Z2[:, 0], "y": Z2[:, 1]})
    if extra_cols:
        for k, v in extra_cols.items():
            df[k] = v
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
