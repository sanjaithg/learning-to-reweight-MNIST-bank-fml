"""Stratified train/val/test splits + clean-val verification.

The validation set MUST be carved out before any noise is injected. We then
verify its quality with four checks following the paper's protocol.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def stratified_split(X: np.ndarray, y: np.ndarray,
                      n_val_per_class: int = 50,
                      test_frac: float = 0.2,
                      seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (train_idx, val_idx, test_idx) preserving per-class stratification."""
    rng = np.random.RandomState(seed)
    train_idx, val_idx, test_idx = [], [], []
    for c in np.unique(y):
        cidx = np.where(y == c)[0]
        rng.shuffle(cidx)
        n_test = max(1, int(len(cidx) * test_frac))
        val_idx.extend(cidx[:n_val_per_class].tolist())
        test_idx.extend(cidx[n_val_per_class:n_val_per_class + n_test].tolist())
        train_idx.extend(cidx[n_val_per_class + n_test:].tolist())
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def verify_val_set(X_train: np.ndarray, y_train: np.ndarray,
                    X_val: np.ndarray, y_val: np.ndarray,
                    y_total: np.ndarray, name: str = "dataset",
                    verbose: bool = True) -> dict:
    """Four checks for validation set quality.

    A — class balance         (counts roughly equal across classes)
    B — label consistency     (RF trained on TRAIN predicts VAL correctly)
    C — val-only learnability (LR trained on VAL fits VAL — labels meaningful)
    D — size sanity           (val << total)

    Returns a dict with the metrics + status; also pretty-prints if verbose.
    """
    report = {"name": name}

    # A
    unique, counts = np.unique(y_val, return_counts=True)
    dist = dict(zip(unique.tolist(), counts.tolist()))
    bal_ratio = counts.min() / counts.max() if counts.max() > 0 else 0
    report["A_class_balance"] = {"dist": dist, "ratio": float(bal_ratio),
                                  "status": "GOOD" if bal_ratio > 0.7 else "WARN"}

    # B
    try:
        rf = RandomForestClassifier(n_estimators=50, random_state=0, n_jobs=-1)
        rf.fit(X_train.reshape(len(X_train), -1), y_train)
        agree = float((rf.predict(X_val.reshape(len(X_val), -1)) == y_val).mean())
        report["B_label_consistency"] = {"agreement": agree,
                                          "status": "GOOD" if agree > 0.80 else "WARN"}
    except Exception as e:
        report["B_label_consistency"] = {"error": str(e)}

    # C
    try:
        Xv = X_val.reshape(len(X_val), -1)
        lr = LogisticRegression(max_iter=500, random_state=0).fit(Xv, y_val)
        score = float(lr.score(Xv, y_val))
        report["C_val_only_acc"] = {"score": score,
                                     "status": "GOOD" if score > 0.60 else "WARN"}
    except Exception as e:
        report["C_val_only_acc"] = {"error": str(e)}

    # D
    pct = len(y_val) / len(y_total)
    report["D_size_sanity"] = {"train": int(len(y_train)), "val": int(len(y_val)),
                                "total": int(len(y_total)), "val_pct": float(pct),
                                "status": "GOOD" if pct < 0.10 else "WARN"}

    if verbose:
        print(f"\n{'═' * 55}")
        print(f"  Val Set Verification: {name}")
        print(f"{'═' * 55}")
        a = report["A_class_balance"]
        print(f"[A] Class balance — {a['dist']}  ratio={a['ratio']:.2f}  [{a['status']}]")
        if "agreement" in report["B_label_consistency"]:
            b = report["B_label_consistency"]
            print(f"[B] Label consistency (RF) — {b['agreement']:.3f}  [{b['status']}]")
        if "score" in report["C_val_only_acc"]:
            c = report["C_val_only_acc"]
            print(f"[C] Val-only accuracy (LR) — {c['score']:.3f}  [{c['status']}]")
        d = report["D_size_sanity"]
        print(f"[D] Size — train={d['train']}  val={d['val']}  "
              f"total={d['total']}  val%={d['val_pct']:.1%}  [{d['status']}]")
        print(f"{'═' * 55}")

    return report
