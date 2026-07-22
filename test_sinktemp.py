"""Tests for softmax column imbalance and the Sinkhorn temperature contraction law."""
import torch

from balance import column_imbalance, sinkhorn, softmax_attention
from contraction import (birkhoff_coefficient, iterations_to_tolerance,
                         projective_diameter)

torch.set_default_dtype(torch.float64)


def _S(n=40, seed=0):
    torch.manual_seed(seed)
    return torch.randn(n, n)


def test_softmax_column_mean_is_exactly_one():
    S = _S()
    for beta in [0.5, 1.0, 4.0]:
        mean, _, _, _ = column_imbalance(S, beta)
        assert abs(mean - 1.0) < 1e-12                # conservation identity


def test_column_imbalance_grows_with_inverse_temperature():
    S = _S()
    _, std1, _, _ = column_imbalance(S, 1.0)
    _, std4, lo4, hi4 = column_imbalance(S, 4.0)
    assert std4 > std1                                # sharper -> more imbalance
    assert lo4 < 0.5 and hi4 > 2.0                    # some key ignored, another over-attended


def test_sinkhorn_fixed_point_is_doubly_stochastic():
    ds = sinkhorn(_S(), 4.0, iters=300)
    assert (ds.sum(1) - 1).abs().max().item() < 1e-9
    assert (ds.sum(0) - 1).abs().max().item() < 1e-9  # every key mass 1


def test_softmax_is_one_sinkhorn_row_step():
    S = _S()
    A = torch.exp(1.5 * S)
    assert torch.allclose(softmax_attention(S, 1.5), A / A.sum(1, keepdim=True))


def test_projective_diameter_is_linear_in_beta():
    S = _S()
    D0 = projective_diameter(S, 1.0)
    for beta in [0.5, 2.0, 3.0]:
        assert abs(projective_diameter(S, beta) - beta * D0) < 1e-12


def test_kappa_goes_to_one_and_iterations_blow_up():
    S = _S()
    assert birkhoff_coefficient(S, 0.5) < birkhoff_coefficient(S, 2.0)   # sharper -> slower
    assert iterations_to_tolerance(S, 0.5) < iterations_to_tolerance(S, 2.0)


def test_per_iteration_contraction_under_kappa_squared():
    S = _S()
    for beta in [1.0, 2.0]:
        A0 = torch.exp(beta * S)
        prev, ratios = None, []
        for t in range(1, 14):
            A = A0.clone()
            for _ in range(t):
                A = A / A.sum(1, keepdim=True)
                A = A / A.sum(0, keepdim=True)
            res = (A / A.sum(1, keepdim=True)).sum(0).sub(1).abs().max().item()
            if prev is not None and prev > 1e-13:
                ratios.append(res / prev)
            prev = res
        kap2 = birkhoff_coefficient(S, beta) ** 2
        assert max(ratios) <= kap2 + 1e-6              # tight upper bound holds


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
