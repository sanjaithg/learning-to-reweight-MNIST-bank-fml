"""Plotting helpers. All figures saved to `out_dir` automatically.

Each function is standalone — feed it the results it needs, get a saved PNG.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_style("whitegrid")

PALETTE = sns.color_palette("colorblind", 10)
METHOD_COLORS = {
    "BASELINE":   PALETTE[0], "RANDOM":     PALETTE[1],
    "PROPORTION": PALETTE[2], "RESAMPLE":   PALETTE[3],
    "HARDMINING": PALETTE[4], "L2RW":       PALETTE[5],
}
METHOD_LABEL = {
    "BASELINE": "Baseline", "RANDOM": "Random",
    "PROPORTION": "Proportion", "RESAMPLE": "Resample",
    "HARDMINING": "Hard Mining", "L2RW": "Ours (L2RW)",
}


def _ensure(out_dir):
    p = Path(out_dir); p.mkdir(parents=True, exist_ok=True); return p


def fig_imbalance(results_by_ratio: Dict[float, Dict[str, List[dict]]],
                   out_dir, title_suffix: str = "") -> Path:
    """Figure 1: test error vs imbalance ratio.

    results_by_ratio: {ratio -> {method -> [metric_dict, ...]} }
    """
    p = _ensure(out_dir)
    ratios = sorted(results_by_ratio.keys())
    methods = list(next(iter(results_by_ratio.values())).keys())
    fig, ax = plt.subplots(figsize=(12, 6))
    for m in methods:
        means, stds = [], []
        for r in ratios:
            errs = [(1 - d["accuracy"]) * 100 for d in results_by_ratio[r][m]]
            means.append(np.mean(errs)); stds.append(np.std(errs))
        lw = 2.5 if m == "L2RW" else 1.5
        marker = "o" if m == "L2RW" else "s"
        ax.errorbar([r * 100 for r in ratios], means, yerr=stds,
                    label=METHOD_LABEL.get(m, m),
                    color=METHOD_COLORS.get(m, "gray"),
                    linewidth=lw, marker=marker, markersize=7, capsize=4)
    ax.set_xlabel("Proportion of majority class (%)", fontsize=13)
    ax.set_ylabel("Test error (%)", fontsize=13)
    ax.set_title(f"Test Error vs Class Imbalance Ratio  {title_suffix}", fontsize=15)
    ax.legend(fontsize=11); ax.tick_params(labelsize=11)
    plt.tight_layout()
    fp = p / "fig1_imbalance_error.png"
    plt.savefig(fp, dpi=150); plt.show(); return fp


def fig_noise(results_by_noise: Dict[float, Dict[str, List[dict]]],
              out_dir, title_suffix: str = "",
              metric: str = "accuracy") -> Path:
    """Figure 2: accuracy (or F1) vs noise ratio."""
    p = _ensure(out_dir)
    noises = sorted(results_by_noise.keys())
    methods = list(next(iter(results_by_noise.values())).keys())
    fig, ax = plt.subplots(figsize=(12, 6))
    for m in methods:
        ys, errs = [], []
        for n in noises:
            vals = [d[metric] * 100 for d in results_by_noise[n][m]]
            ys.append(np.mean(vals)); errs.append(np.std(vals))
        lw = 2.5 if m == "L2RW" else 1.5
        ax.errorbar([n * 100 for n in noises], ys, yerr=errs,
                    label=METHOD_LABEL.get(m, m),
                    color=METHOD_COLORS.get(m, "gray"),
                    linewidth=lw, marker="o", markersize=6, capsize=3)
    ax.set_xlabel("Noise ratio (%)", fontsize=13)
    ax.set_ylabel(f"{metric.replace('_', ' ').title()} (%)", fontsize=13)
    ax.set_title(f"{metric.replace('_', ' ').title()} vs Noise  {title_suffix}", fontsize=15)
    ax.legend(fontsize=11); ax.tick_params(labelsize=11)
    plt.tight_layout()
    fp = p / f"fig2_noise_{metric}.png"
    plt.savefig(fp, dpi=150); plt.show(); return fp


def fig_weight_histogram(clean_w: np.ndarray, noisy_w: np.ndarray,
                          out_dir, title_suffix: str = "") -> Path:
    """Figure 3: weight distribution — the key proof L2RW works."""
    p = _ensure(out_dir)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, cw, nw, t in [(axes[0], clean_w, noisy_w, "All samples"),
                           (axes[1],
                            clean_w[clean_w < np.percentile(clean_w, 99)],
                            noisy_w[noisy_w < np.percentile(noisy_w, 99)],
                            "Zoomed (<99th pct)")]:
        ax.hist(cw, bins=40, alpha=0.6, color="steelblue", density=True, label="Clean")
        ax.hist(nw, bins=40, alpha=0.6, color="tomato",    density=True, label="Noisy")
        ax.set_xlabel("Example weight"); ax.set_ylabel("Density")
        ax.set_title(t); ax.legend()
    fig.suptitle(f"Weight Distribution: Clean vs Noisy  {title_suffix}", fontsize=15)
    plt.tight_layout()
    fp = p / "fig3_weight_histogram.png"
    plt.savefig(fp, dpi=150, bbox_inches="tight"); plt.show(); return fp


def fig_val_ablation(results_by_size: Dict[int, Dict[str, dict]],
                      out_dir) -> Path:
    """Figure 4: accuracy vs val set size (log x)."""
    p = _ensure(out_dir)
    sizes = sorted(results_by_size.keys())
    methods = list(next(iter(results_by_size.values())).keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    for m in methods:
        ys = [results_by_size[s][m]["accuracy"] * 100 for s in sizes]
        ax.semilogx(sizes, ys, "o-", label=METHOD_LABEL.get(m, m),
                    color=METHOD_COLORS.get(m, "gray"),
                    linewidth=2.5 if m == "L2RW" else 1.5, markersize=8)
    ax.set_xlabel("Number of clean validation examples (log)", fontsize=13)
    ax.set_ylabel("Test accuracy (%)", fontsize=13)
    ax.set_title("Val Set Size vs Test Accuracy", fontsize=15)
    ax.legend(fontsize=11); ax.tick_params(labelsize=11)
    plt.tight_layout()
    fp = p / "fig4_val_ablation.png"
    plt.savefig(fp, dpi=150); plt.show(); return fp


def fig_training_curves(curves: Dict[str, dict], out_dir,
                         title_suffix: str = "") -> Path:
    """Figure 5: training curves.  curves = {method: {"steps":..., "train":..., "val":...}}"""
    p = _ensure(out_dir)
    fig, ax = plt.subplots(figsize=(12, 5))
    for m, c in curves.items():
        ax.plot(c["steps"], [v * 100 for v in c["train"]],
                "-", color=METHOD_COLORS.get(m, "gray"),
                label=f"{METHOD_LABEL.get(m, m)} train",
                linewidth=2 if m == "L2RW" else 1.5)
        ax.plot(c["steps"], [v * 100 for v in c["val"]],
                "--", color=METHOD_COLORS.get(m, "gray"),
                label=f"{METHOD_LABEL.get(m, m)} val",
                linewidth=2 if m == "L2RW" else 1.5)
    ax.set_xlabel("Training steps", fontsize=13)
    ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.set_title(f"Training Curves  {title_suffix}", fontsize=15)
    ax.legend(fontsize=10); ax.tick_params(labelsize=11)
    plt.tight_layout()
    fp = p / "fig5_training_curves.png"
    plt.savefig(fp, dpi=150); plt.show(); return fp


def fig_confusion_matrices(cms: Dict[tuple, np.ndarray], class_names: Sequence[str],
                            out_dir) -> Path:
    """Figure 6: 2×2 grid of confusion matrices.

    cms keyed by (noise_type, algorithm).
    """
    p = _ensure(out_dir)
    noise_types = sorted(set(k[0] for k in cms))
    algos = sorted(set(k[1] for k in cms))
    fig, axes = plt.subplots(len(noise_types), len(algos),
                              figsize=(5 * len(algos), 4 * len(noise_types)),
                              squeeze=False)
    for i, nt in enumerate(noise_types):
        for j, alg in enumerate(algos):
            cm = cms[(nt, alg)]
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i][j],
                        xticklabels=[f"Pred {c}" for c in class_names],
                        yticklabels=[f"True {c}" for c in class_names])
            axes[i][j].set_title(f"{nt} — {alg}", fontsize=12)
    fig.suptitle("Confusion Matrices", fontsize=15)
    plt.tight_layout()
    fp = p / "fig6_confusion_matrices.png"
    plt.savefig(fp, dpi=150); plt.show(); return fp


def fig_final_barchart(method_metrics: Dict[str, dict], out_dir,
                        metric: str = "f1_macro",
                        title_suffix: str = "") -> Path:
    """Figure 7: grouped bar of all methods on a single metric."""
    p = _ensure(out_dir)
    methods = list(method_metrics.keys())
    vals = [method_metrics[m][metric] * 100 for m in methods]
    colors = [METHOD_COLORS.get(m, PALETTE[6]) for m in methods]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(np.arange(len(methods)), vals,
                   color=colors, edgecolor="black", linewidth=0.8)
    if "L2RW" in methods:
        bars[methods.index("L2RW")].set_edgecolor("gold")
        bars[methods.index("L2RW")].set_linewidth(3)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=10)
    ax.set_ylabel(f"{metric.replace('_', ' ').title()} (%)", fontsize=13)
    ax.set_title(f"All Methods Comparison ({metric})  {title_suffix}", fontsize=15)
    plt.tight_layout()
    fp = p / "fig7_final_comparison.png"
    plt.savefig(fp, dpi=150); plt.show(); return fp
