"""High-level training runners called from notebooks.

These wrap the L2RW step and baseline trainers so notebook cells stay short
and identical-looking across the three datasets.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .baselines import (hardmining_weight_fn, make_resample_loader,
                         proportion_weight_fn, random_weight_fn, train_nn)
from .l2rw import cycle, evaluate, l2rw_step
from .metrics import eval_metrics


def train_l2rw(train_ds, val_ds, test_ds, model_fn: Callable, n_steps: int,
                lr: float, momentum: float, batch_size: int, n_classes: int,
                device, collect_weights: bool = False,
                log_history: bool = False, progress: bool = True
                ) -> Tuple[dict, List[np.ndarray], List[tuple], List[tuple], torch.nn.Module]:
    """Train one L2RW model. Returns (test_metrics, weight_history, train_hist, val_hist, model)."""
    model = model_fn().to(device)
    optim = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    tr_loader = cycle(DataLoader(train_ds, batch_size=batch_size, shuffle=True))
    vl_loader = cycle(DataLoader(val_ds,   batch_size=len(val_ds), shuffle=True))
    te_loader = DataLoader(test_ds, batch_size=512)

    weight_hist, tr_hist, vl_hist = [], [], []
    log_every = max(1, n_steps // 10)
    iterator = tqdm(range(n_steps), desc="L2RW", leave=False) if progress else range(n_steps)
    for step in iterator:
        xb, yb = next(tr_loader); xv, yv = next(vl_loader)
        xb, yb, xv, yv = (t.to(device) for t in (xb, yb, xv, yv))
        loss, w = l2rw_step(model, xb, yb, xv, yv, optim, meta_lr=lr)
        if collect_weights and step % max(1, n_steps // 20) == 0:
            weight_hist.append(w.cpu().numpy())
        if log_history and (step + 1) % log_every == 0:
            _, tr_acc = evaluate(model, DataLoader(train_ds, batch_size=512), device)
            _, vl_acc = evaluate(model, DataLoader(val_ds,   batch_size=512), device)
            tr_hist.append((step + 1, tr_acc))
            vl_hist.append((step + 1, vl_acc))
    metrics = eval_metrics(model, te_loader, n_classes, device)
    return metrics, weight_hist, tr_hist, vl_hist, model


def train_baseline(name: str, train_ds, val_ds, test_ds, model_fn, n_steps,
                    lr, momentum, batch_size, n_classes, device,
                    weight_fn=None, resample=False) -> dict:
    """Train one baseline model and return its test metrics."""
    model = model_fn().to(device)
    if resample:
        loader = make_resample_loader(train_ds, batch_size, n_classes)
    else:
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    train_nn(model, loader, n_steps, lr, momentum, device, weight_fn=weight_fn)
    return eval_metrics(model, DataLoader(test_ds, batch_size=512), n_classes, device)


def run_all_nn_methods(train_ds, val_ds, test_ds, model_fn, n_steps, lr,
                        momentum, batch_size, n_classes, y_train_np, device,
                        collect_l2rw_weights: bool = False,
                        log_history: bool = False) -> Tuple[Dict[str, dict], dict]:
    """Train every NN method on the same split. Returns (results_dict, l2rw_extras)."""
    results = {}
    results["BASELINE"] = train_baseline(
        "BASELINE", train_ds, val_ds, test_ds, model_fn,
        n_steps, lr, momentum, batch_size, n_classes, device)
    results["RANDOM"] = train_baseline(
        "RANDOM", train_ds, val_ds, test_ds, model_fn,
        n_steps, lr, momentum, batch_size, n_classes, device,
        weight_fn=random_weight_fn())

    cls_freq = np.bincount(y_train_np, minlength=n_classes) / len(y_train_np)
    results["PROPORTION"] = train_baseline(
        "PROPORTION", train_ds, val_ds, test_ds, model_fn,
        n_steps, lr, momentum, batch_size, n_classes, device,
        weight_fn=proportion_weight_fn(cls_freq))

    results["RESAMPLE"] = train_baseline(
        "RESAMPLE", train_ds, val_ds, test_ds, model_fn,
        n_steps, lr, momentum, batch_size, n_classes, device, resample=True)

    results["HARDMINING"] = train_baseline(
        "HARDMINING", train_ds, val_ds, test_ds, model_fn,
        n_steps, lr, momentum, batch_size, n_classes, device,
        weight_fn=hardmining_weight_fn(0.5))

    metrics, wh, tr_h, vl_h, model = train_l2rw(
        train_ds, val_ds, test_ds, model_fn, n_steps, lr, momentum,
        batch_size, n_classes, device,
        collect_weights=collect_l2rw_weights, log_history=log_history)
    results["L2RW"] = metrics
    extras = {"weight_history": wh, "train_hist": tr_h, "val_hist": vl_h,
              "model": model}
    return results, extras
