"""
Experiment 4: IterL2Norm inside a real language model (reproduces Table IV)

Paper setup (Section V-D):
    - pre-trained OPT-125M
    - replace every LayerNorm with IterL2Norm (keeping the trained gamma and beta)
    - measure perplexity on WikiText-2 at 3, 4, 5 and 10 iteration steps
    - FP32, FP16, BFloat16

Paper's finding: perplexity is unchanged (+0.00 to +0.03) from 5 steps on.

FP16 note: OPT's hidden states have large outliers, so the sum of squares m can
pass FP16's maximum (65,504) and become inf, which turns the output into NaN.
"FP16, FP32 sum" accumulates m and runs the iterations in FP32, as hardware
adders often accumulate wider, while everything else stays FP16.
Its evaluation settings (context length, stride) aren't given, so compare the
change from baseline, not the absolute perplexity.

Run this file directly as:
    python exp4_opt.py
Needs: pip install transformers datasets
The first run downloads OPT-125M (~250 MB) and WikiText-2 from Hugging Face.
Outputs go to results/.
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # run any op MPS lacks on the CPU

import csv
import math
import time

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from iterl2norm import iterl2norm

MODEL = "facebook/opt-125m"
CHUNK = 1024                      # tokens per forward pass (non-overlapping)
STEPS = [3, 4, 5, 10]
FP16_MAX = 65504.0
# name: (model format, format for the sum m and the iterations)
FORMATS = {"FP32": (torch.float32, None),
           "FP16": (torch.float16, None),
           "FP16, FP32 sum": (torch.float16, torch.float32),
           "BF16": (torch.bfloat16, None)}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Table IV, OPT-125M on WikiText-2: change in perplexity from baseline
PAPER_DELTA = {"FP32": {3: 0.16, 4: 0.01, 5: 0.00, 10: 0.00},
               "FP16": {3: 0.16, 4: 0.00, 5: 0.00, 10: 0.00},
               "BF16": {3: 0.26, 4: 0.03, 5: 0.03, 10: 0.00}}
PAPER_DELTA["FP16, FP32 sum"] = PAPER_DELTA["FP16"]


class IterL2NormLayer(torch.nn.Module):
    """Drop-in replacement for nn.LayerNorm that uses IterL2Norm."""

    def __init__(self, layernorm, n_iters, acc_dtype=None):
        super().__init__()
        self.weight = layernorm.weight      # trained gamma
        self.bias = layernorm.bias          # trained beta
        self.n_iters = n_iters
        self.acc_dtype = acc_dtype
        self.max_m = 0.0                    # largest sum of squares seen (for the FP16 check)

    def forward(self, x):
        y = x.float() - x.float().mean(dim=-1, keepdim=True)
        self.max_m = max(self.max_m, (y * y).sum(dim=-1).max().item())
        return iterl2norm(x, n_iters=self.n_iters, gamma=self.weight, beta=self.bias,
                          acc_dtype=self.acc_dtype)


def swap_layernorms(module, n_iters, acc_dtype=None):
    """Replace every nn.LayerNorm inside module with IterL2NormLayer. Returns how many."""
    count = 0
    for name, child in module.named_children():
        if isinstance(child, torch.nn.LayerNorm):
            setattr(module, name, IterL2NormLayer(child, n_iters, acc_dtype))
            count += 1
        else:
            count += swap_layernorms(child, n_iters, acc_dtype)
    return count


def set_iters(model, n_iters):
    for m in model.modules():
        if isinstance(m, IterL2NormLayer):
            m.n_iters = n_iters


@torch.no_grad()
def perplexity(model, ids):
    """Perplexity over the token stream, in non-overlapping chunks of CHUNK tokens."""
    total_nll, total_tokens = 0.0, 0
    for start in range(0, ids.size(1) - 1, CHUNK):
        chunk = ids[:, start:start + CHUNK].to(DEVICE)
        if chunk.size(1) < 2:
            break
        logits = model(chunk).logits.float()                  # loss in FP32 for every format
        nll = torch.nn.functional.cross_entropy(
            logits[0, :-1], chunk[0, 1:], reduction="sum")
        total_nll += nll.item()
        total_tokens += chunk.size(1) - 1
    return math.exp(total_nll / total_tokens)


def plot(results, path):
    colors = {"FP32": "#257de0", "FP16, FP32 sum": "#f47230", "BF16": "#00b894"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in colors:                         # plain FP16 is NaN, so it isn't plotted
        deltas = [results[name][n] - results[name]["baseline"] for n in STEPS]
        ax.plot(range(len(STEPS)), deltas, color=colors[name], lw=2, marker="o", ms=6, label=f"{name} (mine)")
        paper_name = "FP16" if name.startswith("FP16") else name
        ax.plot(range(len(STEPS)), [PAPER_DELTA[name][n] for n in STEPS], color=colors[name], lw=1.5,
                ls="--", marker="o", ms=7, mfc="white", label=f"{paper_name} (paper)")
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xticks(range(len(STEPS)))
    ax.set_xticklabels([str(n) for n in STEPS])
    ax.set_xlabel("number of iteration steps", color="#666666")
    ax.set_ylabel("perplexity change from baseline", color="#666666")
    ax.set_title("OPT-125M on WikiText-2: IterL2Norm in place of LayerNorm", color="#191919", loc="left")
    ax.grid(True, color="#e7e7e7", lw=0.8)
    ax.tick_params(colors="#666666")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#cccccc")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    print(f"Device: {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids
    print(f"WikiText-2 test set: {ids.size(1):,} tokens, {math.ceil(ids.size(1) / CHUNK)} chunks of {CHUNK}")

    results = {}
    for name, (dtype, acc_dtype) in FORMATS.items():
        model = AutoModelForCausalLM.from_pretrained(MODEL).to(device=DEVICE, dtype=dtype).eval()
        t0 = time.time()
        results[name] = {"baseline": perplexity(model, ids)}
        print(f"\n{name}  baseline perplexity {results[name]['baseline']:.2f}  ({time.time() - t0:.0f}s)")

        n_swapped = swap_layernorms(model, n_iters=STEPS[0], acc_dtype=acc_dtype)
        print(f"  replaced {n_swapped} LayerNorms with IterL2Norm")
        for n in STEPS:
            set_iters(model, n)
            results[name][n] = perplexity(model, ids)
            delta = results[name][n] - results[name]["baseline"]
            print(f"  {n:2d} steps: {results[name][n]:.2f} ({delta:+.2f})    paper {PAPER_DELTA[name][n]:+.2f}")
        max_m = max(m.max_m for m in model.modules() if isinstance(m, IterL2NormLayer))
        print(f"  largest sum of squares m seen: {max_m:,.0f}  (FP16 max is {FP16_MAX:,.0f})")
        del model

    with open("results/exp4_opt.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["format", "steps", "perplexity", "delta_mine", "delta_paper"])
        for name in FORMATS:
            w.writerow([name, "baseline", results[name]["baseline"], 0.0, 0.0])
            for n in STEPS:
                w.writerow([name, n, results[name][n],
                            results[name][n] - results[name]["baseline"], PAPER_DELTA[name][n]])
    plot(results, "results/exp4_opt.png")
    print("\nSaved results/exp4_opt.csv and results/exp4_opt.png")
