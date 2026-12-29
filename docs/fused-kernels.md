# Fused numerical kernels

The [planner](operator-fusion.md) uses the following contracts. Each composition
has a checked disjoint destination. Finite outputs, signed zeros and infinity
signs must agree bitwise within a build. NaNs must agree in classification.

| Pattern | Computation | Shapes |
|---|---|---|
| AddRelu, AddGelu | activation(a + b) | exact suffix broadcasts |
| AddAdd | (a + b) + c | exact suffix broadcasts |
| MulAdd | (a × b) + c | exact suffix broadcasts |
| Bias | (A B) + b | [M,K], [K,N], [N] |
| BiasRelu, BiasGelu | activation((A B) + b) | same as Bias |
| BiasResidual | ((A B) + b) + r | residual [M,N] |
| AddNorm | LayerNorm(a + r, γ, β, ε) | equal shapes, last-axis vectors |

## Ordering and storage

The first four use one traversal. Each source repeats a contiguous slice.
An exact suffix can be the full shape, a trailing vector or the empty scalar
shape. Expanding an interior singleton or expanding the first result in the
second operation falls back to ordinary broadcasting. Multiplication rounds
before addition. Every sum rounds to FP32 in original operand order.
Reference ReLU maps either zero to positive zero and passes NaN through.
GELU converts the rounded sum to FP64, uses the original libm erfc expression
and explicitly returns negative zero at negative infinity.

AddNorm computes the same FP32 sum on each of three passes for the FP64
mean, population variance and affine output. Epsilon is added before square root.
It shares the normalization loop with the reference. There is no row buffer.
For L elements this costs 2L extra FP32 additions and revisits both sources.
A saved intermediate read/write figure alone overstates the benefit here.

## Final K handling

Register and Hierarchical share the existing column-lane update. A compile-time
switch separates the plain path from a shared epilogue visitor. Accumulators
start at positive zero. Intermediate panels store and reload partial FP32
products in the assigned destination. Only the panel ending at K converts
completed vectors through a fixed array of at most eight FP32 lanes and applies
bias, then the selected post-operation, before the final store. Fringe rows
and columns combine the last scalar update with that same epilogue.
Every column accumulates in increasing K order. No extra matrix, packing,
approximation or arithmetic contraction is required.

For P depth panels the complete microtiles still have P−1 partial stores and
reloads per element. The fringe updates its destination repeatedly. A saved
logical tensor does not imply that all partial stores vanished. Reference,
Reordered, Blocked, Vector and packed snapshot interfaces have no projection
epilogue. Matching element-wise chains remain available.

## Generated code

Separate release diagnostics on x86-64 Windows with Rust 1.100.0 counted static
assembly sites in the two microtile visitor bodies, including all tile sizes
and fallbacks. Use [the reproduction commands](fusion-benchmarks.md) for the
exact script and build flags.

| Build and visitor | Instructions | Packed mul/add | YMM mul | Vector stores to stack | Jumps | Bounds panic references | erfc references |
|---|---:|---:|---:|---:|---:|---:|---:|
| Generic plain | 8655 | 156/156 | 0 | 52 | 1224 | 4 | 0 |
| Generic epilogue | 16695 | 210/210 | 0 | 227 | 2225 | 80 | 104 |
| AVX2 plain | 11605 | 135/135 | 57 | 681 | 1084 | 5 | 0 |
| AVX2 epilogue | 19067 | 175/175 | 77 | 826 | 2067 | 93 | 104 |

Packed multiplication and addition survive both builds. The shared epilogue
body contains scalar bias and activation work, including scalar erfc calls.
AVX extract sites increase from 36 to 41. There is no guarantee of a vectorized
bias or ReLU store. No FMA-family mnemonic appeared in either kernel assembly
file, including MulAdd. Stack references increase, consistent with additional
temporary storage or register pressure. These include saves and local arrays.
The counts cannot isolate spills, attribute instructions to an individual
post-operation, measure dynamic branches or establish the cause of a slowdown.
