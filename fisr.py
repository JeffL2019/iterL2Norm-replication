"""
FISR baseline: layer normalization using the fast inverse square root
(the Quake III trick), as compared against IterL2Norm in Table I.

Assumption: the paper does not give its exact FISR setup, so this uses the
standard version (magic-number guess + one Newton step).

Run this file directly as:
    python fisr.py
"""

import math
import torch

from iterl2norm import iterl2norm


def fast_inv_sqrt(m):
    """
    Approximate 1/sqrt(m) with FISR
    Only works for formats with an 8-bit exponent (FP32, BFloat16).
    Example: 
        m = 20
        Float32:  0 10000011 01000000000000000000000       <- full 32 bits
        Bfloat16: 0 10000011 0100000                       <- top 16 bits of FP32
        Float16:  0 10011    0100000000                    <- recalculate exponent bits
    """
    if m.dtype == torch.float32:
        # Read the 32 float bits as an integer
        i = m.view(torch.int32)
        # Bit manipulation (Magic number)
        # 1. Shift the bits of the float to the right by 1. This divides by 2
        # 2. Subtract the result from the magic number
        i = 0x5F3759DF - (i >> 1)
        # Read back as float
        guess = i.view(torch.float32)
    elif m.dtype == torch.bfloat16:
        # BFloat16 is the top 16 bits of FP32, so use the top half of the magic number
        i = m.view(torch.int16)
        i = 0x5F37 - (i >> 1)
        guess = i.view(torch.bfloat16)
    else:
        raise ValueError("FISR needs an 8-bit exponent: use float32 or bfloat16")

    # One Newton step: guess <- guess * (1.5 - 0.5 * m * guess^2)
    return guess * (1.5 - 0.5 * m * guess * guess)


def fisr_layernorm(x, gamma=None, beta=None):
    """Layer normalization using FISR for 1/sqrt(m). Same steps as IterL2Norm otherwise."""
    d = x.shape[-1]

    y = x - x.mean(dim=-1, keepdim=True)
    m = (y * y).sum(dim=-1, keepdim=True)

    # The only difference from IterL2Norm: how 1/sqrt(m) is found
    a = fast_inv_sqrt(m)

    y_hat = math.sqrt(d) * a * y

    if gamma is not None:
        y_hat = gamma * y_hat
    if beta is not None:
        y_hat = y_hat + beta
    return y_hat


if __name__ == "__main__":
    torch.manual_seed(0)
    d = 768
    n_iters = 5

    x = torch.rand(1000, d) * 2 - 1

    # Ground truth
    ref = torch.nn.functional.layer_norm(x, (d,))

    print(f"Average / max absolute error vs. PyTorch LayerNorm (d = {d})")
    for dtype in [torch.float32, torch.bfloat16]:
        out_iter = iterl2norm(x.to(dtype), n_iters=n_iters).float()
        out_fisr = fisr_layernorm(x.to(dtype)).float()
        err_iter = (out_iter - ref).abs()
        err_fisr = (out_fisr - ref).abs()
        print(f"  {str(dtype):16s} IterL2Norm ({n_iters} iters)  avg {err_iter.mean():.2e}   max {err_iter.max():.2e}")
        print(f"  {'':16s} FISR                  avg {err_fisr.mean():.2e}   max {err_fisr.max():.2e}")

    # WFISR on a single vector: the bit-trick guess, then one Newton step
    v = x[:1]
    y = v - v.mean()
    m = (y * y).sum()
    target = 1 / torch.sqrt(m)
    i = 0x5F3759DF - (m.view(torch.int32) >> 1)
    guess = i.view(torch.float32)
    refined = fast_inv_sqrt(m)
    print(f"\nOne vector: true a = 1/sqrt(m) = {target:.8f}")
    print(f"  bit-trick guess:  a = {guess:.8f}   relative error {abs(guess - target) / target:.1e}")
    print(f"  after 1 Newton:   a = {refined:.8f}   relative error {abs(refined - target) / target:.1e}")