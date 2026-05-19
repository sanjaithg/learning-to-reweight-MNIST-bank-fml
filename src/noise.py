"""Label-noise injection.

Two settings from Ren et al. (2018):
- UniformFlip   : each label has prob `p` of becoming a random *other* class
- BackgroundFlip: minority-class labels have prob `p` of becoming the majority class

Both return a NEW array; the input is not modified.
Noise is injected ONLY into training labels — val and test are never touched.
"""
from __future__ import annotations

import numpy as np


def inject_uniform_noise(y_train: np.ndarray, noise_ratio: float,
                          n_classes: int, seed: int = 42) -> np.ndarray:
    """UniformFlip: each label → random other class with prob=noise_ratio."""
    if noise_ratio <= 0:
        return y_train.copy()
    rng = np.random.RandomState(seed)
    y_noisy = y_train.copy()
    flip_mask = rng.rand(len(y_train)) < noise_ratio
    for i in np.where(flip_mask)[0]:
        choices = [c for c in range(n_classes) if c != y_train[i]]
        y_noisy[i] = rng.choice(choices)
    return y_noisy


def inject_background_flip(y_train: np.ndarray, noise_ratio: float,
                            minority_class: int, majority_class: int,
                            seed: int = 42) -> np.ndarray:
    """BackgroundFlip: minority → majority with prob=noise_ratio.

    This combines class imbalance with label noise: the noise is asymmetric and
    target-specific, simulating annotators missing rare positive instances.
    """
    if noise_ratio <= 0:
        return y_train.copy()
    rng = np.random.RandomState(seed)
    y_noisy = y_train.copy()
    min_idx = np.where(y_train == minority_class)[0]
    flip = rng.rand(len(min_idx)) < noise_ratio
    y_noisy[min_idx[flip]] = majority_class
    return y_noisy


def noise_report(y_clean: np.ndarray, y_noisy: np.ndarray) -> dict:
    """Diagnostic counts for a noise injection."""
    n_flipped = int((y_clean != y_noisy).sum())
    return {
        "n_total": len(y_clean),
        "n_flipped": n_flipped,
        "actual_noise_rate": n_flipped / len(y_clean),
        "clean_dist": dict(zip(*[a.tolist() for a in np.unique(y_clean, return_counts=True)])),
        "noisy_dist": dict(zip(*[a.tolist() for a in np.unique(y_noisy, return_counts=True)])),
    }
