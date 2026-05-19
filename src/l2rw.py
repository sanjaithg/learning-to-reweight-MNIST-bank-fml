"""Learning to Reweight Examples — Algorithm 1 from Ren et al. (ICML 2018).

Algorithm 1 (per outer step t):
  1. ε ← 0 (per-example weights, requires_grad=True)
  2. l_f(θ, ε) = Σ_i ε_i * CE(model(x_f_i), y_f_i)
  3. ∇_θ l_f  with create_graph=True (so we can differentiate again)
  4. virtual update: θ̂ = θ − α ∇_θ l_f
  5. l_g(θ̂) on clean validation batch
  6. meta-gradient: ∂ l_g / ∂ ε
  7. w̃ = max(−∂l_g/∂ε, 0); w = w̃ / Σ w̃  (eqs 8-9, with δ for all-zero case)
  8. real SGD step using w
"""
from __future__ import annotations

from typing import Dict, Iterator, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


def _params_buffers(model: nn.Module) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    return ({n: p for n, p in model.named_parameters()},
            {n: b for n, b in model.named_buffers()})


def l2rw_step(model, x_train, y_train, x_val, y_val, optimizer,
              meta_lr: float | None = None) -> Tuple[float, torch.Tensor]:
    """One L2RW outer step. Returns (reweighted_train_loss, per_example_weights)."""
    if meta_lr is None:
        meta_lr = optimizer.param_groups[0]["lr"]

    params, buffers = _params_buffers(model)
    keys = list(params.keys())
    vals = [params[k] for k in keys]

    n = x_train.shape[0]
    eps = torch.zeros(n, device=x_train.device, requires_grad=True)

    def inner_loss(pvals, ev):
        pd = dict(zip(keys, pvals))
        logits = functional_call(model, (pd, buffers), (x_train,))
        per_ex = F.cross_entropy(logits, y_train, reduction="none")
        return (ev * per_ex).sum()

    grads_theta = torch.autograd.grad(inner_loss(vals, eps), vals, create_graph=True)
    fast = [p - meta_lr * g for p, g in zip(vals, grads_theta)]

    fast_dict = dict(zip(keys, fast))
    val_logits = functional_call(model, (fast_dict, buffers), (x_val,))
    val_loss = F.cross_entropy(val_logits, y_val)
    grad_eps, = torch.autograd.grad(val_loss, eps)

    w_tilde = torch.clamp(-grad_eps, min=0.0)
    w_sum = w_tilde.sum()
    if float(w_sum) == 0.0:
        w = torch.zeros_like(w_tilde)
    else:
        w = w_tilde / (w_sum + 1e-8)

    optimizer.zero_grad()
    logits = model(x_train)
    per_ex = F.cross_entropy(logits, y_train, reduction="none")
    loss = (w.detach() * per_ex).sum()
    loss.backward()
    optimizer.step()
    return float(loss.detach()), w.detach()


@torch.no_grad()
def evaluate(model, loader, device) -> Tuple[float, float]:
    """Return (mean_loss, accuracy) on the loader."""
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
        total += yb.size(0)
    model.train()
    return loss_sum / max(total, 1), correct / max(total, 1)


def cycle(loader) -> Iterator:
    """Infinite iterator over a DataLoader."""
    while True:
        for b in loader:
            yield b
