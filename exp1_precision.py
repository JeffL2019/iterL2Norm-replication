"""
Experiment 1: precision across input lengths (reproduces Fig. 3)

Paper setup (Section V-A):
    - lengths 64 <= d <= 1024        (assumed here: steps of 64)
    - FP32, FP16, BFloat16
    - 1,000 random vectors per length, uniform in (-1, 1)
    - 5 iteration steps
    - error = |IterL2Norm - PyTorch LayerNorm| (absolute error)

Paper's reported averages over all lengths (max in brackets):
    FP32  2.23e-4 (5.0e-1)
    FP16  5.26e-4 (4.9e-1)
    BF16  3.07e-3 (6.8e-1)

Run this file directly as:
    python exp1_precision.py
Outputs go to results/.
"""

import csv
import os

import matplotlib.pyplot as plt
import torch

from iterl2norm import iterl2norm

N_VECTORS = 1000
N_ITERS = 5
LENGTHS = list(range(64, 1025, 64))
FORMATS = {"FP32": torch.float32, "FP16": torch.float16, "BF16": torch.bfloat16}
PAPER_AVG = {"FP32": 2.23e-4, "FP16": 5.26e-4, "BF16": 3.07e-3}
PAPER_MAX = {"FP32": 5.0e-1, "FP16": 4.9e-1, "BF16": 6.8e-1}


def measure(d, dtype, seed=0):
    """Average and max absolute error for 1,000 random vectors of length d."""
    torch.manual_seed(seed)
    x = torch.rand(N_VECTORS, d) * 2 - 1
    ref = torch.nn.functional.layer_norm(x, (d,))          # ground truth, FP32
    out = iterl2norm(x.to(dtype), n_iters=N_ITERS).float()
    err = (out - ref).abs()
    return err.mean().item(), err.max().item()


def plot(results, path):
    colors = {"FP32": "#257de0", "FP16": "#f47230", "BF16": "#00b894"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in [(axes[0], "avg", "Average absolute error"),
                           (axes[1], "max", "Maximum absolute error")]:
        for name in FORMATS:
            ys = [results[name][d][key] for d in LENGTHS]
            ax.plot(LENGTHS, ys, color=colors[name], linewidth=2,
                    marker="o", markersize=4, label=name)
        ax.set_yscale("log")
        ax.set_title(title, color="#191919", loc="left")
        ax.set_xlabel("input length d", color="#666666")
        ax.set_xticks([64, 256, 512, 768, 1024])
        ax.grid(True, color="#e7e7e7", linewidth=0.8)
        ax.tick_params(colors="#666666")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cccccc")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"IterL2Norm precision vs. PyTorch LayerNorm "
                 f"({N_VECTORS} vectors per length, {N_ITERS} iterations)",
                 color="#191919")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    results = {name: {} for name in FORMATS}
    for name, dtype in FORMATS.items():
        for d in LENGTHS:
            avg, mx = measure(d, dtype)
            results[name][d] = {"avg": avg, "max": mx}

    # Per-length table
    print(f"{'d':>5} | " + " | ".join(f"{n:^19s}" for n in FORMATS))
    print(f"{'':>5} | " + " | ".join(f"{'avg':>9s} {'max':>9s}" for _ in FORMATS))
    for d in LENGTHS:
        row = " | ".join(f"{results[n][d]['avg']:9.2e} {results[n][d]['max']:9.2e}" for n in FORMATS)
        print(f"{d:5d} | {row}")

    # Overall averages, to compare with the numbers in the paper's text
    print("\nAverage over all lengths (max over all lengths) vs. paper")
    for name in FORMATS:
        avg = sum(results[name][d]["avg"] for d in LENGTHS) / len(LENGTHS)
        mx = max(results[name][d]["max"] for d in LENGTHS)
        print(f"  {name}:  mine {avg:.2e} ({mx:.1e})    paper {PAPER_AVG[name]:.2e} ({PAPER_MAX[name]:.1e})")

    # Save raw numbers and the figure
    with open("results/exp1_precision.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["format", "d", "avg_abs_error", "max_abs_error"])
        for name in FORMATS:
            for d in LENGTHS:
                w.writerow([name, d, results[name][d]["avg"], results[name][d]["max"]])
    plot(results, "results/exp1_precision.png")
    print("\nSaved results/exp1_precision.csv and results/exp1_precision.png")
