"""Metric definitions used everywhere.

For imbalanced settings, F1-macro is the PRIMARY metric — it weights all
classes equally, so a model that predicts only the majority class scores low.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                              f1_score, precision_score, recall_score,
                              roc_auc_score)


@torch.no_grad()
def eval_metrics(model, loader, n_classes: int, device) -> dict:
    """Returns a dict with all comparison metrics for one model on one loader."""
    model.eval()
    all_probs, all_preds, all_targets = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_targets.append(yb.cpu().numpy())
    model.train()
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs, axis=0)

    out = {
        "accuracy":        float((y_true == y_pred).mean()),
        "f1_macro":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    try:
        if n_classes == 2:
            out["auc_roc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            out["auc_prc"] = float(average_precision_score(y_true, y_prob[:, 1]))
        else:
            out["auc_roc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            out["auc_prc"] = float(average_precision_score(y_true, y_prob, average="macro"))
    except Exception:
        out["auc_roc"] = float("nan")
        out["auc_prc"] = float("nan")
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return out


def sk_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Same metric set computed from sklearn predictions/probabilities."""
    out = {
        "accuracy":        float((y_true == y_pred).mean()),
        "f1_macro":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc_roc": float("nan"), "auc_prc": float("nan"),
    }
    if y_prob is not None:
        try:
            n_cls = y_prob.shape[1] if y_prob.ndim == 2 else 2
            if n_cls == 2:
                p = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                out["auc_roc"] = float(roc_auc_score(y_true, p))
                out["auc_prc"] = float(average_precision_score(y_true, p))
            else:
                out["auc_roc"] = float(roc_auc_score(y_true, y_prob,
                                                      multi_class="ovr", average="macro"))
                out["auc_prc"] = float(average_precision_score(y_true, y_prob, average="macro"))
        except Exception:
            pass
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return out
