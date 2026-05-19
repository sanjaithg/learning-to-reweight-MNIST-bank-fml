"""Dataset loaders + cleaning.

- MNIST (binary 4-vs-9 by default; supports any class pair)
- Thyroid Disease (UCI ann-thyroid, id=102 or 179)
- Bank Marketing (UCI, id=222)

All loaders return numpy arrays (X, y).
For MNIST imbalance, see `make_imbalanced_mnist` which also builds the
train/val/test split with a small balanced clean validation set.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import TensorDataset
from torchvision import datasets, transforms


# ─── containers ──────────────────────────────────────────────────────────
@dataclass
class SplitData:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    train_arrays: Tuple[np.ndarray, np.ndarray]
    val_arrays:   Tuple[np.ndarray, np.ndarray]
    test_arrays:  Tuple[np.ndarray, np.ndarray]


# ─── MNIST ────────────────────────────────────────────────────────────────
def load_mnist(root: str = "../data"):
    tfm = transforms.ToTensor()
    tr = datasets.MNIST(root, train=True,  download=True, transform=tfm)
    te = datasets.MNIST(root, train=False, download=True, transform=tfm)
    Xtr = tr.data.numpy().astype(np.float32) / 255.0
    ytr = tr.targets.numpy().astype(np.int64)
    Xte = te.data.numpy().astype(np.float32) / 255.0
    yte = te.targets.numpy().astype(np.int64)
    return Xtr, ytr, Xte, yte


def make_imbalanced_mnist(class_a: int = 4, class_b: int = 9,
                          total_per_class_balanced: int = 2500,
                          imbalance_ratio: float = 0.9,
                          n_val_per_class: int = 5,
                          seed: int = 0,
                          root: str = "../data") -> SplitData:
    """Binary MNIST split. class_a = minority, class_b = majority.

    `imbalance_ratio` is the fraction of training set belonging to majority.
    The validation set is balanced and clean, held out BEFORE noise injection.
    """
    rng = np.random.RandomState(seed)
    Xtr, ytr, Xte, yte = load_mnist(root)

    n_total = 2 * total_per_class_balanced
    n_majority = int(n_total * imbalance_ratio)
    n_minority = n_total - n_majority

    idx_a = np.where(ytr == class_a)[0]; rng.shuffle(idx_a)
    idx_b = np.where(ytr == class_b)[0]; rng.shuffle(idx_b)

    val_a, pool_a = idx_a[:n_val_per_class], idx_a[n_val_per_class:]
    val_b, pool_b = idx_b[:n_val_per_class], idx_b[n_val_per_class:]
    train_idx = np.concatenate([pool_a[:n_minority], pool_b[:n_majority]])
    rng.shuffle(train_idx)

    Xtr_arr = Xtr[train_idx][:, None, :, :]
    ytr_arr = (ytr[train_idx] == class_b).astype(np.int64)
    vi = np.concatenate([val_a, val_b])
    Xval_arr = Xtr[vi][:, None, :, :]
    yval_arr = (ytr[vi] == class_b).astype(np.int64)
    mask = (yte == class_a) | (yte == class_b)
    Xte_arr = Xte[mask][:, None, :, :]
    yte_arr = (yte[mask] == class_b).astype(np.int64)

    return SplitData(
        train=TensorDataset(torch.from_numpy(Xtr_arr), torch.from_numpy(ytr_arr)),
        val=TensorDataset(torch.from_numpy(Xval_arr), torch.from_numpy(yval_arr)),
        test=TensorDataset(torch.from_numpy(Xte_arr), torch.from_numpy(yte_arr)),
        train_arrays=(Xtr_arr, ytr_arr),
        val_arrays=(Xval_arr, yval_arr),
        test_arrays=(Xte_arr, yte_arr),
    )


# ─── Thyroid (UCI) ────────────────────────────────────────────────────────
def load_thyroid(synthetic_fallback: bool = True) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Returns (X, y, report_dict) after cleaning.

    Tries ucimlrepo first; falls back to a synthetic stand-in if offline.
    Cleaning: drop dups, encode categoricals, impute median, IQR-clip, standardise.
    """
    report = {"source": None, "before": {}, "after": {}}
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=102)   # thyroid disease (allbp variant)
        X = ds.data.features.copy()
        y_df = ds.data.targets.copy()
        report["source"] = "ucimlrepo:102"
    except Exception as e:
        if not synthetic_fallback:
            raise
        rng = np.random.RandomState(0)
        X = pd.DataFrame(rng.randn(7200, 21), columns=[f"f{i}" for i in range(21)])
        y_df = pd.DataFrame({"Class": rng.choice([1, 2, 3], size=7200,
                                                  p=[0.92, 0.05, 0.03])})
        report["source"] = f"synthetic_fallback ({e})"

    report["before"]["shape"] = X.shape
    report["before"]["nulls"] = int(X.isnull().sum().sum())
    report["before"]["duplicates"] = int(X.duplicated().sum())

    # drop duplicates
    dup = X.duplicated(keep="first")
    X, y_df = X[~dup].reset_index(drop=True), y_df[~dup].reset_index(drop=True)

    # encode target
    y_col = y_df.columns[0]
    y = LabelEncoder().fit_transform(y_df[y_col].astype(str))

    # encode categoricals
    for c in X.select_dtypes(include="object").columns:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))

    # impute median
    for c in X.columns:
        if X[c].isnull().sum() > 0:
            X[c] = X[c].fillna(X[c].median())

    # IQR clip numeric
    for c in X.select_dtypes(include=np.number).columns:
        Q1, Q3 = X[c].quantile(0.25), X[c].quantile(0.75)
        IQR = Q3 - Q1
        if IQR > 0:
            X[c] = X[c].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

    # standardise
    X_arr = StandardScaler().fit_transform(X.values).astype(np.float32)

    report["after"]["shape"] = X_arr.shape
    report["after"]["nulls"] = int(np.isnan(X_arr).sum())
    uniq, cnt = np.unique(y, return_counts=True)
    report["after"]["class_dist"] = dict(zip(uniq.tolist(), cnt.tolist()))
    return X_arr, y.astype(np.int64), report


# ─── Bank Marketing (UCI) ─────────────────────────────────────────────────
def load_bank(synthetic_fallback: bool = True) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Returns (X, y, report_dict) after cleaning.

    Cleaning includes:
      - drop 'duration' (data leakage as noted by the dataset authors)
      - 'unknown' → NaN → median impute
      - one-hot encode nominal cats
      - IQR clip + StandardScaler
    """
    report = {"source": None, "before": {}, "after": {}}
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=222)
        X = ds.data.features.copy()
        y_df = ds.data.targets.copy()
        report["source"] = "ucimlrepo:222"
    except Exception as e:
        if not synthetic_fallback:
            raise
        rng = np.random.RandomState(1)
        X = pd.DataFrame(rng.randn(41188, 20), columns=[f"f{i}" for i in range(20)])
        y_df = pd.DataFrame({"y": rng.choice(["yes", "no"], size=41188, p=[0.12, 0.88])})
        report["source"] = f"synthetic_fallback ({e})"

    report["before"]["shape"] = X.shape

    # drop leakage column
    if "duration" in X.columns:
        X.drop(columns=["duration"], inplace=True)
        report["before"]["dropped_duration"] = True

    # 'unknown' → NaN
    X.replace("unknown", np.nan, inplace=True)
    report["before"]["nulls_after_unknown"] = int(X.isnull().sum().sum())

    dup = X.duplicated(keep="first")
    X, y_df = X[~dup].reset_index(drop=True), y_df[~dup].reset_index(drop=True)

    # binary-encode obvious yes/no columns
    for c in X.columns:
        non_null = X[c].dropna()
        if non_null.isin(["yes", "no"]).all() and len(non_null) > 0:
            X[c] = X[c].map({"yes": 1, "no": 0})

    # one-hot encode remaining objects
    obj_cols = X.select_dtypes(include="object").columns.tolist()
    if obj_cols:
        X = pd.get_dummies(X, columns=obj_cols, dummy_na=True)

    # impute median
    for c in X.columns:
        if X[c].isnull().sum() > 0:
            X[c] = X[c].fillna(X[c].median())

    # IQR clip numeric
    for c in X.select_dtypes(include=np.number).columns:
        Q1, Q3 = X[c].quantile(0.25), X[c].quantile(0.75)
        IQR = Q3 - Q1
        if IQR > 0:
            X[c] = X[c].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

    # encode target
    y_col = y_df.columns[0]
    y = (y_df[y_col].astype(str).str.strip() == "yes").astype(np.int64).values

    X_arr = StandardScaler().fit_transform(X.values).astype(np.float32)
    report["after"]["shape"] = X_arr.shape
    report["after"]["nulls"] = int(np.isnan(X_arr).sum())
    uniq, cnt = np.unique(y, return_counts=True)
    report["after"]["class_dist"] = dict(zip(uniq.tolist(), cnt.tolist()))
    return X_arr, y, report
