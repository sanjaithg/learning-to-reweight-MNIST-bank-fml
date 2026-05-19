"""Classical ML baselines from the FML course.

Implements:
  - LogisticRegression  : plain, class-balanced, +SMOTE
  - DecisionTree        : plain, class-balanced
  - GradientBoosting    : default
  - AdaBoost            : default
  - SVM (RBF)           : plain, class-balanced, +SMOTE
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                                RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .metrics import sk_metrics


def _try_smote(X, y, seed=42):
    """Returns (X_res, y_res, ok). Falls back gracefully if imblearn missing."""
    try:
        from imblearn.over_sampling import SMOTE
        # k_neighbors must be < smallest class size
        cls_counts = np.bincount(y.astype(int))
        k = max(1, min(5, int(cls_counts.min()) - 1))
        if k < 1:
            return X, y, False
        sm = SMOTE(random_state=seed, k_neighbors=k)
        Xr, yr = sm.fit_resample(X, y)
        return Xr, yr, True
    except Exception:
        return X, y, False


def run_logreg_suite(Xtr, ytr, Xte, yte, seed: int = 42) -> Dict[str, dict]:
    """Three LR variants: plain, class-balanced, +SMOTE."""
    out = {}

    # plain
    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(Xtr, ytr)
    out["LR_plain"] = sk_metrics(yte, clf.predict(Xte), clf.predict_proba(Xte))

    # balanced
    clf = LogisticRegression(max_iter=500, random_state=seed, class_weight="balanced")
    clf.fit(Xtr, ytr)
    out["LR_balanced"] = sk_metrics(yte, clf.predict(Xte), clf.predict_proba(Xte))

    # SMOTE
    Xr, yr, ok = _try_smote(Xtr, ytr, seed)
    if ok:
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(Xr, yr)
        out["LR_SMOTE"] = sk_metrics(yte, clf.predict(Xte), clf.predict_proba(Xte))
    return out


def run_tree_suite(Xtr, ytr, Xte, yte, seed: int = 42) -> Dict[str, dict]:
    """Decision Tree + ensemble boosting (Gradient + AdaBoost)."""
    out = {}
    configs = [
        ("DT_plain",    DecisionTreeClassifier(max_depth=10, random_state=seed)),
        ("DT_balanced", DecisionTreeClassifier(max_depth=10, class_weight="balanced",
                                                random_state=seed)),
        ("GradBoost",   GradientBoostingClassifier(n_estimators=100, max_depth=4,
                                                    random_state=seed)),
        ("AdaBoost",    AdaBoostClassifier(n_estimators=100, random_state=seed)),
    ]
    for name, clf in configs:
        clf.fit(Xtr, ytr)
        yp = clf.predict(Xte)
        yprob = clf.predict_proba(Xte) if hasattr(clf, "predict_proba") else None
        out[name] = sk_metrics(yte, yp, yprob)
    return out


def run_svm_suite(Xtr, ytr, Xte, yte, seed: int = 42,
                  max_train: int = 3000) -> Dict[str, dict]:
    """SVM is O(n^2); subsample for speed. Three variants."""
    out = {}
    n = min(max_train, len(Xtr))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(Xtr), n, replace=False)
    Xs, ys = Xtr[idx], ytr[idx]

    for name, kw in [("SVM_plain", {}), ("SVM_balanced", {"class_weight": "balanced"})]:
        clf = SVC(kernel="rbf", C=1.0, probability=True, random_state=seed, **kw)
        clf.fit(Xs, ys)
        out[name] = sk_metrics(yte, clf.predict(Xte), clf.predict_proba(Xte))

    Xr, yr, ok = _try_smote(Xs, ys, seed)
    if ok:
        clf = SVC(kernel="rbf", C=1.0, probability=True, random_state=seed)
        clf.fit(Xr, yr)
        out["SVM_SMOTE"] = sk_metrics(yte, clf.predict(Xte), clf.predict_proba(Xte))
    return out
