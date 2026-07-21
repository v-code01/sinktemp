"""Softmax attention conserves total mass but not per-key mass: its column sums have mean
exactly 1 while individual keys are over- or under-attended, and Sinkhorn is exactly what
drives every key to mass 1.

Softmax attention row-normalizes `A = exp(beta S)` (with `beta` the inverse temperature,
the `1/sqrt(d_k)` score scale), and by Sander et al. this is exactly the first half-step of
Sinkhorn's algorithm, which alternately row- and column-normalizes to the unique
doubly-stochastic matrix `D1 A D2`.

Because every row of the softmax matrix `P` sums to 1, the total mass is `n`, so the
column-sum vector `c_j = sum_i P_ij` has mean exactly 1: total attention emitted equals
total attention received, a conservation identity softmax satisfies on average. But per
key, `c_j != 1`, and the dispersion of `c` is the exact key over- and under-attention. It
widens with the inverse temperature: sharper attention makes some keys receive several
times the mass and others almost none. Sinkhorn's fixed point sets every `c_j = 1`, so each
key receives exactly total mass 1, a per-key conservation softmax cannot provide in one
step.
"""
from __future__ import annotations

import torch


def softmax_attention(S, beta=1.0):
    """Row-normalized exp(beta S): softmax attention = one Sinkhorn row-step."""
    A = torch.exp(beta * S)
    return A / A.sum(1, keepdim=True)


def sinkhorn(S, beta=1.0, iters=200):
    """Doubly-stochastic Sinkhorn limit of exp(beta S)."""
    A = torch.exp(beta * S)
    for _ in range(iters):
        A = A / A.sum(1, keepdim=True)
        A = A / A.sum(0, keepdim=True)
    return A


def column_imbalance(S, beta=1.0):
    """(mean, std, min, max) of the softmax column sums; mean is exactly 1."""
    c = softmax_attention(S, beta).sum(0)
    return c.mean().item(), c.std().item(), c.min().item(), c.max().item()


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    S = torch.randn(48, 48)

    print("softmax column sums have mean exactly 1, per-key imbalance grows with inverse temp:")
    for beta in [1, 2, 4]:
        mean, std, lo, hi = column_imbalance(S, beta)
        print(f"  beta={beta}: colsum mean {mean:.15f}, std {std:.3f}, min {lo:.3f}, max {hi:.2f}")

    ds = sinkhorn(S, 4.0)
    print(f"\nSinkhorn drives every row and column to mass 1 (key conservation):")
    print(f"  row sums [{ds.sum(1).min().item():.6f}, {ds.sum(1).max().item():.6f}],"
          f" col sums [{ds.sum(0).min().item():.6f}, {ds.sum(0).max().item():.6f}]")
