# iterL2Norm-replication
PyTorch replication of “IterL2Norm: Fast Iterative L2-Normalization” (Ye et al., DATE 2025).

IterL2Norm computes LayerNorm with only multiply and add: it guesses 1/√m from the exponent of m, then corrects the guess a few times. No square root or division, so LayerNorm can run on an AI accelerator instead of the host.

## Files
- `iterl2norm.py`: the paper's method. Optional `acc_dtype` sums m in a wider format (needed for FP16 in OPT).
- `fisr.py`: baseline, using the Quake III fast inverse square root (FP32 and BF16 only).
- `exp1_precision.py`: Fig. 3, error across input lengths.
- `exp2_convergence.py`: Fig. 4, error vs. number of iterations.
- `exp3_vs_fisr.py`: Table I, IterL2Norm vs. FISR at OPT lengths.
- `exp4_opt.py`: Table IV, perplexity of OPT-125M with IterL2Norm in place of LayerNorm.
- `cuda/iterl2norm.cu`: IterL2Norm as a fused CUDA kernel that keeps each vector on-chip (in progress).

## Results

### Exp 1: precision across input lengths (Fig. 3)
![Precision across input lengths](results/exp1_precision.png)

1,000 random vectors per length, uniform in (−1, 1), 5 iterations, vs. PyTorch `layer_norm`. Lengths 64–1024 in steps of 64 (assumed; the paper doesn't list them).

| Format | Avg error (mine) | Avg error (paper) |
|---|---|---|
| FP32 | 1.62e-4 | 2.23e-4 |
| FP16 | 3.85e-4 | 5.26e-4 |
| BF16 | 2.65e-3 | 3.07e-3 |

- **Averages reproduce** in all three formats.
- **FP16 and BF16 are flat:** format rounding sets their error.
- **FP32 swings ~50× between lengths.** λ comes from m's exponent, so λm depends on where m falls between two powers of 2. Near 0.5, 5 steps converge fully (~1e-5, e.g. d = 512); near 0.8, they don't (~6e-4, e.g. d = 704).
- **Max errors don't reproduce** (mine ~2e-3 to 3e-2, paper 0.49–0.68). Likely FPGA hardware details.

### Exp 2: convergence vs. iterations (Fig. 4)
![Convergence vs. iterations](results/exp2_convergence.png)

1,000 random vectors, 0–10 iterations, at the paper's d = 1024 plus d = 704 (the slowest length from Exp 1, my addition).

| Iterations | d = 1024 FP32 | d = 1024 BF16 | d = 704 FP32 | d = 704 BF16 |
|---|---|---|---|---|
| 0 | 1.6e-1 | 1.6e-1 | 3.8e-2 | 3.9e-2 |
| 5 | 1.3e-5 | 2.3e-3 | 6.3e-4 | 3.9e-3 |
| 10 | 1.3e-5 | 2.3e-3 | 8.2e-6 | 3.9e-3 |

- **d = 1024 reproduces the paper:** all formats flatten by step 5 (BF16 by step 2, FP16 by step 3).
- **For FP32 it depends on length:** at d = 704, FP32 is still improving at step 10. FP16 and BF16 hit their rounding floor early either way.
- **FP32's 1.3e-5 floor is PyTorch's ε,** not the algorithm. `layer_norm` adds ε = 1e-5; against ε = 0 the error drops to 4.9e-7 (5 steps) and 4.0e-8 (10 steps).

### Exp 3: IterL2Norm vs. FISR (Table I)
![IterL2Norm vs. FISR](results/exp3_vs_fisr.png)

1,000 random vectors per length, 5 iterations, at OPT's embedding lengths (768–12,288). Solid = mine, dashed = paper.

| | IterL2Norm wins (mine) | IterL2Norm wins (paper) |
|---|---|---|
| FP32 | 8 / 9 | 6 / 9 |
| BF16 | 6 / 9 | 5 / 9 |

- **The headline reproduces:** IterL2Norm beats FISR at most lengths in both formats.
- **BF16 is a near tie** (~2–3e-3 for both): format rounding dominates.
- **FP32 slow lengths don't match the paper's.** Mine are slow at 768, 2560, 5120 and 12288; the paper's at 1024, 2048, 4096 and 7168. Both swing with length, but at different lengths. No λ constant I tried (0.345–0.8) reproduces the paper's pattern, so its hardware likely sets λ or m slightly differently.
- **The paper's FP32 errors go below 1.3e-5** (e.g. 3.0e-6 at d = 2560), so its ground truth has no ε = 1e-5 floor. Its 1.3e-5 at d = 768 is not that floor; my guess in Exp 2 was wrong.
- **FISR differs too:** the paper's FISR error shrinks steadily with d; mine doesn't. The paper doesn't give its FISR setup.

### Exp 4: inside OPT-125M (Table IV)
![Perplexity change in OPT-125M](results/exp4_opt.png)

Pre-trained OPT-125M on the WikiText-2 test set (287,645 tokens, 1,024-token chunks). All 25 LayerNorms replaced with IterL2Norm, keeping the trained γ and β. Baseline perplexity is 31.75 (the paper's is 18.21; its eval settings aren't given), so compare the change.

| Steps | FP32 | FP16 | FP16, FP32 sum | BF16 | Paper (FP32 / FP16 / BF16) |
|---|---|---|---|---|---|
| 3 | −0.03 | NaN | −0.03 | −0.01 | +0.16 / +0.16 / +0.26 |
| 4 | +0.00 | NaN | −0.00 | +0.02 | +0.01 / +0.00 / +0.03 |
| 5 | +0.01 | NaN | +0.01 | +0.03 | +0.00 / +0.00 / +0.03 |
| 10 | +0.01 | NaN | +0.01 | +0.02 | +0.00 / +0.00 / +0.00 |

- **The headline reproduces:** at 5 steps, perplexity is unchanged (+0.01 FP32, +0.03 BF16, matching the paper's BF16).
- **Plain FP16 overflows.** OPT's hidden states have large outliers, so m reaches ~160,000, past FP16's max of 65,504. It becomes inf and the output turns to NaN. PyTorch's own LayerNorm avoids this by computing in FP32 internally.
- **Summing m in FP32 fixes it,** with results matching FP32. The paper reports normal FP16 numbers but doesn't say how m was accumulated.
- **BF16 doesn't overflow:** it has FP32's 8-bit exponent, so it can hold large m.
- **3 steps is already enough here,** unlike the paper's +0.16 to +0.26. Changes of ±0.03 are noise.

### CUDA kernel (in progress)
A fused kernel on a GTX 1080: each block reads one vector into registers once, runs the whole LayerNorm on-chip, and writes once. No square root or division on the GPU.

- **Accuracy matches the Python version** to ~1e-6, with the same fast and slow FP32 lengths.
- **Long vectors are memory-bound** at ~180–190 GB/s (~60% of the 1080's peak).
- **Short vectors are slower than they should be.** The first version used 115 registers per thread, so only 2 blocks fit per SM. A version sized to each length is next.

Build: `nvcc -O3 -arch=sm_61 -o iterl2norm iterl2norm.cu`
