"""
Experiment 3: IterL2Norm vs. FISR at OPT embedding lengths (reproduces Table I)

Paper setup (Section V-A):
    - lengths used by OPT models: 768 to 12,288
    - FP32 and BFloat16 only (FISR needs an 8-bit exponent)
    - 1,000 random vectors per length, uniform in (-1, 1), 5 iterations
    - average absolute error vs. PyTorch LayerNorm

Paper's claim: IterL2Norm beats FISR in 6 of 9 lengths (FP32) and 5 of 9 (BF16).

Run this file directly as:
    python exp3_vs_fisr.py
Outputs go to results/.
"""

import csv
import os

import matplotlib.pyplot as plt
import torch

from fisr import fisr_layernorm
from iterl2norm import iterl2norm

N_VECTORS = 1000
N_ITERS = 5
FORMATS = {"FP32": torch.float32, "BF16": torch.bfloat16}

# Table I, average absolute errors: {d: (IterL2Norm FP32, FISR FP32, IterL2Norm BF16, FISR BF16)}
PAPER = {
    768:   (1.32e-5,  4.124e-4, 2.195e-3, 2.294e-3),
    1024:  (1.987e-4, 3.104e-4, 2.243e-3, 2.235e-3),
    2048:  (6.176e-3, 1.544e-4, 7.423e-3, 2.142e-3),
    2560:  (3.0e-6,   1.232e-4, 2.069e-3, 2.137e-3),
    4096:  (1.516e-4, 7.67e-5,  2.129e-3, 2.154e-3),
    5120:  (3.2e-6,   6.13e-5,  2.008e-3, 2.124e-3),
    7168:  (2.061e-3, 4.35e-5,  2.456e-3, 2.109e-3),
    9216:  (2.03e-5,  3.37e-5,  2.160e-3, 2.129e-3),
    12288: (1.5e-6,   2.51e-5,  2.070e-3, 2.185e-3),
}
LENGTHS = list(PAPER)


def measure(d, dtype, seed=0):
    """Average absolute error of IterL2Norm and FISR for 1,000 random vectors of length d."""
    torch.manual_seed(seed)
    x = torch.rand(N_VECTORS, d) * 2 - 1
    ref = torch.nn.functional.layer_norm(x, (d,))          # ground truth, FP32
    err_iter = (iterl2norm(x.to(dtype), n_iters=N_ITERS).float() - ref).abs().mean().item()
    err_fisr = (fisr_layernorm(x.to(dtype)).float() - ref).abs().mean().item()
    return err_iter, err_fisr


def plot(mine, path):
    blue, orange = "#257de0", "#f47230"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (k, name) in zip(axes, enumerate(FORMATS)):
        ax.plot(LENGTHS, [mine[name][d][0] for d in LENGTHS], color=blue, lw=2, marker="o", ms=5, label="IterL2Norm (mine)")
        ax.plot(LENGTHS, [mine[name][d][1] for d in LENGTHS], color=orange, lw=2, marker="o", ms=5, label="FISR (mine)")
        ax.plot(LENGTHS, [PAPER[d][2 * k] for d in LENGTHS], color=blue, lw=1.5, ls="--", marker="o", ms=6,
                mfc="white", label="IterL2Norm (paper)")
        ax.plot(LENGTHS, [PAPER[d][2 * k + 1] for d in LENGTHS], color=orange, lw=1.5, ls="--", marker="o", ms=6,
                mfc="white", label="FISR (paper)")
        ax.set_xscale("log", base=2)
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks(LENGTHS)
        ax.set_xticklabels([str(d) for d in LENGTHS], rotation=45)
        if name == "FP32":
            ax.set_yscale("log")   # FP32 spans 4 orders of magnitude; BF16 stays near 2e-3
        ax.set_title(name, color="#191919", loc="left")
        ax.set_xlabel("input length d", color="#666666")
        ax.grid(True, color="#e7e7e7", linewidth=0.8)
        ax.tick_params(colors="#666666")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cccccc")
    axes[0].set_ylabel("average absolute error", color="#666666")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"IterL2Norm vs. FISR ({N_VECTORS} vectors per length, {N_ITERS} iterations)", color="#191919")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    mine = {name: {d: measure(d, dtype) for d in LENGTHS} for name, dtype in FORMATS.items()}

    for k, name in enumerate(FORMATS):
        print(f"\n{name}: average absolute error")
        print(f"{'d':>6} | {'Iter (mine)':>11} {'FISR (mine)':>11} {'winner':>6} | {'Iter (paper)':>12} {'FISR (paper)':>12} {'winner':>6}")
        wins_mine = wins_paper = 0
        for d in LENGTHS:
            it, fi = mine[name][d]
            pit, pfi = PAPER[d][2 * k], PAPER[d][2 * k + 1]
            wins_mine += it < fi
            wins_paper += pit < pfi
            print(f"{d:6d} | {it:11.2e} {fi:11.2e} {'Iter' if it < fi else 'FISR':>6} | "
                  f"{pit:12.2e} {pfi:12.2e} {'Iter' if pit < pfi else 'FISR':>6}")
        print(f"IterL2Norm wins: mine {wins_mine}/9, paper {wins_paper}/9")

    with open("results/exp3_vs_fisr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["format", "d", "iterl2norm_mine", "fisr_mine", "iterl2norm_paper", "fisr_paper"])
        for k, name in enumerate(FORMATS):
            for d in LENGTHS:
                w.writerow([name, d, *mine[name][d], PAPER[d][2 * k], PAPER[d][2 * k + 1]])
    plot(mine, "results/exp3_vs_fisr.png")
    print("\nSaved results/exp3_vs_fisr.csv and results/exp3_vs_fisr.png")
