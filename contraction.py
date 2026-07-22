"""The rate at which Sinkhorn repairs the per-key imbalance is set by the attention scores'
projective diameter, which is exactly linear in the inverse temperature, so the cost of
enforcing key conservation grows exponentially as attention sharpens.

Sinkhorn converges linearly in the Hilbert projective metric, and the per-half-step
contraction is bounded by the Birkhoff coefficient `kappa = tanh(Delta / 4)`, where `Delta`
is the projective diameter of `A = exp(beta S)`. In log scale this is the maximal
four-point score discrepancy,

    Delta = max_{k, l} [ max_i (beta S_ik - beta S_il) - min_i (beta S_ik - beta S_il) ] ,

the largest range, over query rows, of any key pair's log-odds. Because the log of
`exp(beta S)` is `beta S`, the diameter is exactly linear in the inverse temperature:

    Delta(beta) = beta * Delta_0 .

So `kappa(beta) = tanh(beta Delta_0 / 4) -> 1` as `beta -> inf`: sharper attention (larger
scores, lower temperature) makes doubly-stochasticization converge arbitrarily slowly. The
residual contracts by at most `kappa^2` per full iteration, so the iterations to reach a
key-conservation tolerance scale as `log(tol) / log(tanh(beta Delta_0 / 4))`, which grows
like `exp(beta Delta_0 / 2)` for large `beta`. The `tanh(Delta / 4)` factor is the Birkhoff
worst-case (supremum) contraction over the cone; generic residuals contract faster, so it
is a tight upper bound approached only near the extremal directions. The load-bearing exact
statements are the linear law `Delta(beta) = beta Delta_0` and the doubly-stochastic
fixed point.
"""
from __future__ import annotations

import math

import torch


def projective_diameter(S, beta=1.0):
    """Delta = max_{k,l} range over query rows of (beta S[:,k] - beta S[:,l])."""
    L = beta * S
    n = S.shape[1]
    best = 0.0
    for k in range(n):
        for l in range(n):
            d = L[:, k] - L[:, l]
            best = max(best, (d.max() - d.min()).item())
    return best


def birkhoff_coefficient(S, beta=1.0):
    """kappa = tanh(Delta / 4), the worst-case per-half-step contraction."""
    return math.tanh(projective_diameter(S, beta) / 4)


def iterations_to_tolerance(S, beta, tol=1e-6):
    """Upper bound on Sinkhorn iterations to reach key-conservation tolerance tol."""
    kappa = birkhoff_coefficient(S, beta)
    if kappa >= 1.0:
        return math.inf
    return math.log(tol) / math.log(kappa ** 2)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    S = torch.randn(48, 48)
    D0 = projective_diameter(S, 1.0)

    print(f"projective diameter is exactly linear in inverse temperature (Delta_0 = {D0:.4f}):")
    for beta in [0.5, 1, 2, 3]:
        D = projective_diameter(S, beta)
        print(f"  beta={beta}: Delta {D:.4f}, beta*Delta_0 {beta*D0:.4f},"
              f" kappa = tanh(Delta/4) {math.tanh(D/4):.5f}")

    print("\nthe iteration cost of key conservation grows exponentially with sharpness:")
    for beta in [0.5, 1.0, 1.5, 2.0]:
        it = iterations_to_tolerance(S, beta)
        print(f"  beta={beta}: iterations to 1e-6 <= {it:.1f}" if math.isfinite(it)
              else f"  beta={beta}: iterations to 1e-6 -> unbounded (kappa -> 1)")
