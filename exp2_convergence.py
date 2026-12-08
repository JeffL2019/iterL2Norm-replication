"""
Experiment 2: convergence vs. number of iterations (reproduces Fig. 4)

Paper setup (Section V-A):
    - d = 1024
    - FP32, FP16, BFloat16
    - 1,000 random vectors, uniform in (-1, 1)
    - average absolute error vs. PyTorch LayerNorm, for each number of iteration steps

Paper's finding: FP16 and BFloat16 converge within 5 steps; FP32 needs a few
more, but its error after 5 steps is already far below FP16's and BFloat16's.

Addition (not in the paper): d = 1024 is a "fast" length (lambda*m ~ 0.53, see
Experiment 1), so this also runs d = 704, a "slow" length (lambda*m ~ 0.73),
to show the worst-case convergence speed.

Run this file directly as:
    python exp2_convergence.py
Outputs go to results/.
"""

import csv
import os

import matplotlib.pyplot as plt
import torch

from iterl2norm import iterl2norm

N_VECTORS = 1000
ITERS = list(range(0, 11))
LENGTHS = {1024: "paper's length", 704: "slow length, my addition"}
FORMATS = {"FP32": torch.float32, "FP16": torch.float16, "BF16": torch.bfloat16}


def measure(d, dtype, n_iters, seed=0):
    """Average absolute error for 1,000 random vectors of length d."""
    torch.manual_seed(seed)
    x = torch.rand(N_VECTORS, d) * 2 - 1
    ref = torch.nn.functional.layer_norm(x, (d,))          # ground truth, FP32
    out = iterl2norm(x.to(dtype), n_iters=n_iters).float()
    return (out - ref).abs().mean().item()


def plot(results, path):
    colors = {"FP32": "#257de0", "FP16": "#f47230", "BF16": "#00b894"}
    fig, axes = plt.subplots(1, len(LENGTHS), figsize=(11, 4.2), sharey=True)
    for ax, (d, note) in zip(axes, LENGTHS.items()):
        for name in FORMATS:
            ys = [results[d][name][n] for n in ITERS]
            ax.plot(ITERS, ys, color=colors[name], linewidth=2,
                    marker="o", markersize=4, label=name)
        ax.axvline(5, color="#999999", linewidth=1, linestyle="--")
        ax.set_yscale("log")
        ax.set_title(f"d = {d} ({note})", color="#191919", loc="left")
        ax.set_xlabel("number of iteration steps", color="#666666")
        ax.set_xticks(ITERS)
        ax.grid(True, color="#e7e7e7", linewidth=0.8)
        ax.tick_params(colors="#666666")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cccccc")
    axes[0].set_ylabel("average absolute error", color="#666666")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"IterL2Norm convergence ({N_VECTORS} vectors; dashed line = 5 steps, the paper's setting)",
                 color="#191919")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    results = {d: {name: {} for name in FORMATS} for d in LENGTHS}
    for d in LENGTHS:
        for name, dtype in FORMATS.items():
            for n in ITERS:
                results[d][name][n] = measure(d, dtype, n)

    for d, note in LENGTHS.items():
        print(f"\nd = {d} ({note}): average absolute error")
        print(f"{'steps':>5} | " + " | ".join(f"{n:>8s}" for n in FORMATS))
        for n in ITERS:
            print(f"{n:5d} | " + " | ".join(f"{results[d][name][n]:8.2e}" for name in FORMATS))

    with open("results/exp2_convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d", "format", "iterations", "avg_abs_error"])
        for d in LENGTHS:
            for name in FORMATS:
                for n in ITERS:
                    w.writerow([d, name, n, results[d][name][n]])
    plot(results, "results/exp2_convergence.png")
    print("\nSaved results/exp2_convergence.csv and results/exp2_convergence.png")
