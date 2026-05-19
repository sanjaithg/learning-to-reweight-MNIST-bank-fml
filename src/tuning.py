"""Optuna hyper-parameter tuning for L2RW.

Runs a short L2RW training (n_trial_steps) for each trial, then evaluates on
the validation set. Uses TPESampler for efficient search.

The tuning is done on the noisy/imbalanced training data — the same setup we
care about — so the best hyperparameters are tuned for the L2RW model that
will later run the full experiments.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import optuna
import torch
from torch.utils.data import DataLoader

from .l2rw import cycle, evaluate, l2rw_step

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_l2rw(model_builder: Callable[[dict], torch.nn.Module],
              train_ds, val_ds,
              device,
              search_space: dict,
              n_trials: int = 15,
              n_trial_steps: int = 200,
              seed: int = 42,
              show_progress: bool = True) -> Dict:
    """Optuna study optimising val accuracy.

    `model_builder(trial_params) -> nn.Module`  — should already place model on device.
    `search_space` — dict of {param_name: ("type", *args)}, supported types:
        ("float", low, high, log)
        ("int",   low, high)
        ("cat",   [choices])

    Returns dict with: best_params, best_value, all_trials.
    """
    def suggest(trial, name, spec):
        kind = spec[0]
        if kind == "float":
            low, high = spec[1], spec[2]
            log = len(spec) > 3 and spec[3]
            return trial.suggest_float(name, low, high, log=log)
        if kind == "int":
            return trial.suggest_int(name, spec[1], spec[2])
        if kind == "cat":
            return trial.suggest_categorical(name, spec[1])
        raise ValueError(f"Unknown spec type: {kind}")

    def objective(trial):
        params = {n: suggest(trial, n, s) for n, s in search_space.items()}
        torch.manual_seed(seed); np.random.seed(seed)
        model = model_builder(params).to(device)
        optim = torch.optim.SGD(model.parameters(),
                                 lr=params.get("lr", 1e-3),
                                 momentum=params.get("momentum", 0.9))
        batch_size = int(params.get("batch_size", 100))
        tr_loader = cycle(DataLoader(train_ds, batch_size=batch_size, shuffle=True))
        vl_loader = cycle(DataLoader(val_ds,   batch_size=len(val_ds), shuffle=True))

        for _ in range(n_trial_steps):
            xb, yb = next(tr_loader)
            xv, yv = next(vl_loader)
            xb, yb = xb.to(device), yb.to(device)
            xv, yv = xv.to(device), yv.to(device)
            try:
                l2rw_step(model, xb, yb, xv, yv, optim,
                          meta_lr=params.get("lr", 1e-3))
            except RuntimeError:
                # Bad config (e.g. NaN); penalise
                return 0.0

        _, val_acc = evaluate(model, DataLoader(val_ds, batch_size=512), device)
        return val_acc

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=show_progress)

    return {
        "best_params": study.best_params,
        "best_value":  float(study.best_value),
        "all_trials": [(t.number, t.value, t.params) for t in study.trials
                        if t.value is not None],
    }
