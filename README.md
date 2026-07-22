# sinktemp

Softmax attention conserves total mass but not per-key mass: its column sums have mean
exactly 1 while individual keys are over- or under-attended, and the imbalance widens with
attention sharpness. Sinkhorn attention repairs it to exact per-key conservation, and the
rate at which it does so is set by the scores' projective diameter, which is exactly linear
in the inverse temperature, so the cost of enforcing key conservation grows exponentially
as attention sharpens.

Softmax attention row-normalizes `A = exp(beta S)` with `beta` the inverse temperature, and
by Sander et al. this is exactly the first half-step of Sinkhorn's algorithm, which
alternately row- and column-normalizes `A` to the unique doubly-stochastic `D1 A D2`.

## Softmax conserves total but not per-key mass

Every row of the softmax matrix sums to 1, so the total mass is `n` and the column-sum
vector `c_j = sum_i P_ij` has mean exactly 1 (measured `1.000000000000000` at every
temperature): total attention emitted equals total received, a conservation identity
softmax satisfies on average. But per key `c_j != 1`, and the dispersion of `c` is the exact
key over- and under-attention. It widens with the inverse temperature: at `beta = 1` the
column sums range `[0.76, 1.44]`, at `beta = 4` they range `[0.12, 2.96]`, one key
over-attended threefold and another nearly ignored. Sinkhorn's fixed point sets every
`c_j = 1` (measured row and column sums all `1.000000`), a per-key conservation softmax
cannot provide in one step.

## The repair rate is exactly linear in inverse temperature

Sinkhorn converges linearly in the Hilbert projective metric with per-half-step contraction
bounded by the Birkhoff coefficient `kappa = tanh(Delta / 4)`, where `Delta` is the
projective diameter of `A`, the maximal four-point score discrepancy

    Delta = max_{k,l} [ max_i (beta S_ik - beta S_il) - min_i (beta S_ik - beta S_il) ] .

Because the log of `exp(beta S)` is `beta S`, the diameter is exactly linear in the inverse
temperature, `Delta(beta) = beta Delta_0` (measured to `1e-12`). So
`kappa(beta) = tanh(beta Delta_0 / 4) -> 1` as `beta -> inf` (measured `0.886, 0.993,
0.99997, 1.0` at `beta = 0.5, 1, 2, 3`): sharper attention makes doubly-stochasticization
converge arbitrarily slowly. The residual contracts by at most `kappa^2` per full iteration,
so iterations to a key-conservation tolerance scale as `log(tol) / log(kappa^2)`, growing
like `exp(beta Delta_0 / 2)` (measured `57, 945, 15635, 258638` iterations to `1e-6` at
`beta = 0.5, 1, 1.5, 2`). Enforcing per-key conservation is cheap for diffuse attention and
exponentially expensive for sharp attention.

## Layout

- `balance.py`: softmax attention as one Sinkhorn row-step, the mean-1 column conservation
  identity, the temperature-widening per-key imbalance, and the doubly-stochastic fixed
  point.
- `contraction.py`: the projective diameter as the four-point score discrepancy, the exact
  `Delta(beta) = beta Delta_0` law, the Birkhoff `kappa = tanh(Delta/4)`, and the
  iteration-cost blow-up.
- `test_sinktemp.py`: the mean-1 identity, the growing imbalance, the doubly-stochastic
  limit, softmax as one row-step, the linear diameter law, the `kappa -> 1` blow-up, and the
  per-iteration contraction bound.

## Reproduce

```
python balance.py
python contraction.py
python test_sinktemp.py
```

## Note

The Sinkformer paper shows softmax is the first Sinkhorn iteration and that the limit is
doubly stochastic, with a gradient-flow interpretation; it has no convergence-rate analysis
and quantifies the column imbalance only qualitatively. Sinkhorn convergence (Sinkhorn 1964)
and the Birkhoff `tanh(Delta / 4)` Hilbert-metric contraction (Birkhoff 1957, Franklin and
Lorenz) are classical, and this repository claims neither. What is here is their exact
instantiation for attention: the mean-1 softmax column conservation identity with its
measured per-key imbalance, the projective diameter read as the four-point score
discrepancy, the exact linear temperature law `Delta(beta) = beta Delta_0`, and the
exponential blow-up of the key-conservation iteration cost with attention sharpness. The
`tanh(Delta / 4)` factor is the Birkhoff worst-case contraction over the cone, a tight upper
bound approached only near the extremal directions (generic residuals contract faster); the
load-bearing exact statements are the linear diameter law and the doubly-stochastic fixed
point. Measuring the iteration cost on real attention scores from a small model is the named
extension.
