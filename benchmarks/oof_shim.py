"""Run the existing baseline scripts on the SAME 5 folds as the proposed model.

the proposed Transformer-MoE is
evaluated with strict 5-fold CV over the whole cohort (fold file written by
pcr_coco_icu/script/kfold_oof_los.py). Baselines must use identical held-out
folds, so this shim swaps the *split* of each baseline script for the fold
assignment and leaves every model / preprocessing detail untouched.

How: `install()` replaces sklearn's `train_test_split` before the baseline script is
imported. A call that splits the FULL sample set becomes "test = fold k" (k cycles
1..K per call, one call per run). A call that splits the remaining data (the
validation carve-out) stays random, but its size is set so the validation set is 10%
of the whole cohort -- i.e. the same 70/10/20 proportions as the proposed model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn.model_selection as ms
from sklearn.utils import _safe_indexing

_real_tts = ms.train_test_split


class OOF:
    K = 5
    fold_df: pd.DataFrame | None = None
    id_to_fold: dict = {}
    id_to_los: dict = {}
    sorted_ids: np.ndarray | None = None
    sorted_fold: np.ndarray | None = None
    sorted_los: np.ndarray | None = None
    row_ids: np.ndarray | None = None      # set by scripts whose samples are CSV rows (Benchmark 4)
    counter = 0
    n_full = 0
    log: list = []

    @classmethod
    def load(cls, folds_csv: str, k: int = 5):
        df = pd.read_csv(folds_csv).sort_values("icustay_id").reset_index(drop=True)
        cls.K = k
        cls.fold_df = df
        cls.sorted_ids = df["icustay_id"].to_numpy()
        cls.sorted_fold = df["fold"].to_numpy()
        cls.sorted_los = df["real_los_days"].to_numpy()
        cls.id_to_fold = dict(zip(df["icustay_id"], df["fold"]))
        cls.id_to_los = dict(zip(df["icustay_id"], df["real_los_days"]))
        cls.n_full = len(df)
        cls.counter = 0

    @classmethod
    def set_row_ids(cls, ids):
        cls.row_ids = np.asarray(ids).astype(np.int64)

    # -- sample -> fold vector, aligned & verified ---------------------------------
    @classmethod
    def fold_vector(cls, n: int, y) -> np.ndarray:
        y = np.asarray(y, dtype=float).ravel()
        if cls.row_ids is not None and len(cls.row_ids) == n:      # row-level samples
            fv = np.array([cls.id_to_fold[i] for i in cls.row_ids])
            los = np.array([cls.id_to_los[i] for i in cls.row_ids])
            assert np.allclose(los, y, rtol=1e-3, atol=1e-3), "row-level LOS does not match the fold file"
            return fv
        assert n == cls.n_full, f"sample count {n} != fold-file cohort {cls.n_full}"
        assert np.allclose(cls.sorted_los, y, rtol=1e-3, atol=1e-3), \
            "targets do not align with the fold file when samples are ordered by icustay_id"
        return cls.sorted_fold

    # -- 3-way split for scripts that build train/val/test index sets themselves ---
    @classmethod
    def split_three(cls, ids, y):
        ids = np.asarray(ids).astype(np.int64)
        fv = np.array([cls.id_to_fold[i] for i in ids])
        assert np.allclose(np.array([cls.id_to_los[i] for i in ids]), np.asarray(y, float), rtol=1e-3, atol=1e-3)
        k = cls.counter % cls.K + 1
        cls.counter += 1
        test = np.where(fv == k)[0]
        rest = np.where(fv != k)[0]
        rng = np.random.default_rng(1000 + k)
        perm = rng.permutation(rest)
        n_val = int(np.floor(0.10 * len(ids)))                      # val = 10% of the cohort
        cls.log.append((k, len(perm) - n_val, n_val, len(test)))
        print(f"[oof-shim] fold {k}: train={len(perm)-n_val} val={n_val} test={len(test)}", flush=True)
        return perm[n_val:], perm[:n_val], test


def _tts(*arrays, test_size=None, train_size=None, random_state=None, shuffle=True, stratify=None):
    n = len(arrays[0])
    full = (n == OOF.n_full) or (OOF.row_ids is not None and n == len(OOF.row_ids))
    if full and OOF.fold_df is not None:
        fv = OOF.fold_vector(n, arrays[1] if len(arrays) > 1 else arrays[0])
        k = OOF.counter % OOF.K + 1
        OOF.counter += 1
        test = np.where(fv == k)[0]
        trainval = np.where(fv != k)[0]
        print(f"[oof-shim] fold {k}: trainval={len(trainval)} test={len(test)}", flush=True)
        out = []
        for a in arrays:
            out += [_safe_indexing(a, trainval), _safe_indexing(a, test)]
        return out
    # validation carve-out from the remaining folds: make val = 10% of the whole cohort
    if test_size is not None and abs(float(test_size) - 0.1) < 1e-9 and OOF.fold_df is not None:
        rest_frac = 1.0 - 1.0 / OOF.K
        test_size = 0.10 / rest_frac
    return _real_tts(*arrays, test_size=test_size, train_size=train_size,
                     random_state=random_state, shuffle=shuffle, stratify=stratify)


def install(folds_csv: str, k: int = 5):
    OOF.load(folds_csv, k)
    ms.train_test_split = _tts
    return OOF
