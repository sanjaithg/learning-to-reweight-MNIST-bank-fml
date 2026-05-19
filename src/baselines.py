"""Neural-network reweighting baselines compared against L2RW.

  PLAIN       — standard cross-entropy
  PROPORTION  — inverse class-frequency (oracle for imbalance)
  RESAMPLE    — balanced mini-batch via WeightedRandomSampler
  HARDMINING  — pick highest-loss examples each batch
  RANDOM      — rectified Gaussian weights (paper's eq. 16)

All baselines share a generic `train_nn` function with an optional weight fn.
"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


def train_nn(model: nn.Module, train_loader: Iterator, n_steps: int,
              lr: float, momentum: float, device: torch.device,
              weight_fn: Callable | None = None) -> None:
    """Generic NN trainer. If weight_fn is None → standard CE."""
    optim = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model.train()
    it = iter(train_loader)
    for _ in range(n_steps):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(train_loader); xb, yb = next(it)
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        per_ex = F.cross_entropy(logits, yb, reduction="none")
        if weight_fn is None:
            loss = per_ex.mean()
        else:
            w = weight_fn(xb, yb, per_ex.detach())
            w = w / (w.sum() + 1e-8)
            loss = (w * per_ex).sum()
        optim.zero_grad(); loss.backward(); optim.step()


def proportion_weight_fn(class_freqs: np.ndarray) -> Callable:
    """Returns a weight function that weights examples by 1/class_frequency."""
    inv = 1.0 / np.clip(class_freqs, 1e-6, None)
    inv = inv / inv.sum() * len(inv)
    inv_t = torch.tensor(inv, dtype=torch.float32)
    def fn(x, y, per_ex):
        return inv_t.to(y.device)[y]
    return fn


def hardmining_weight_fn(top_frac: float = 0.5) -> Callable:
    """Keep top `top_frac` highest-loss examples (uniform weight on them)."""
    def fn(x, y, per_ex):
        k = max(1, int(top_frac * per_ex.numel()))
        thresh = torch.topk(per_ex, k).values.min()
        return (per_ex >= thresh).float()
    return fn


def random_weight_fn() -> Callable:
    """Eq. 16 of the paper: w_i ∝ max(z_i, 0), z_i ~ N(0,1)."""
    def fn(x, y, per_ex):
        z = torch.randn_like(per_ex)
        return torch.clamp(z, min=0.0)
    return fn


def make_resample_loader(dataset: TensorDataset, batch_size: int,
                          num_classes: int) -> DataLoader:
    """DataLoader with WeightedRandomSampler so each mini-batch is class-balanced."""
    y = dataset.tensors[1].numpy()
    cls_counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    cls_w = 1.0 / np.clip(cls_counts, 1.0, None)
    sample_w = cls_w[y]
    sampler = WeightedRandomSampler(torch.from_numpy(sample_w).double(),
                                     num_samples=len(y), replacement=True)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler)
