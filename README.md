# iterL2Norm-replication
Replication of “IterL2Norm: Fast Iterative L2-Normalization” (Ye et al., DATE 2025) in PyTorch: precision, convergence, and OPT-125M perplexity experiments.

## Files
- `iterl2norm.py`: the paper's method. It computes LayerNorm by finding 1/√m from an exponent-based guess plus iterative multiply-add corrections, with no square root or division.
- `fisr.py`: the baseline the paper compares against. It finds 1/√m with the Quake III fast inverse square root (bit trick plus one Newton step), in FP32 and BFloat16 only.
- `exp1_precision.py`: reproduces Fig. 3, the precision across input lengths 64–1024 in FP32, FP16, and BFloat16.

## Results

### Experiment 1: precision across input lengths (Fig. 3)

![IterL2Norm precision across input lengths](results/exp1_precision.png)

Setup: 1,000 random vectors per length, uniform in (−1, 1), 5 iterations, compared against PyTorch's `layer_norm` in FP32. Lengths are 64 to 1024 in steps of 64 (the paper does not list its exact lengths).

| Format | Average error (mine) | Average error (paper) |
|---|---|---|
| FP32 | 1.62e-4 | 2.23e-4 |
| FP16 | 3.85e-4 | 5.26e-4 |
| BF16 | 2.65e-3 | 3.07e-3 |

**Takeaways**

- **The average precision reproduces.** All three formats land within about 30% of the paper, in the same order.
- **FP16 and BF16 are flat across lengths**, because their error is set by the format's rounding, not by the algorithm.
- **FP32 swings by about 50× between neighboring lengths.** The update converges at a rate of |1 − 2λm| per step, and λ is set from the exponent of m alone. So λm depends on where m = ‖y‖² falls between two powers of 2. Just above a power of 2, λm ≈ 0.5 and five steps converge almost fully (about 1e-5 error, e.g. d = 512, 960, 1024). Just below the next one, λm approaches 0.8, each step only halves the error, and five steps leave up to about 6e-4 (e.g. d = 704). Because m ≈ d/3 for these inputs, this shows up as the sawtooth in the FP32 line.
- **Max errors do not reproduce.** My errors are about 2e-3 to 3e-2; the paper reports 0.49 to 0.68 from its FPGA implementation, as rare outliers. These likely come from hardware details (such as adder rounding) that plain PyTorch arithmetic does not model.
