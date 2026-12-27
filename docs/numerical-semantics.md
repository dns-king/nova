# FP32 rewrite rules

The [kernel specification](mathematical-specification.md) applies at both compilation and execution. Comparisons assume the same binary, platform and floating-point environment, including normal handling of subnormals. Finite values, signed zeros and signed infinities must match bit for bit. A NaN must remain a NaN. Payload and signaling state are outside the contract.

* Fold only expressions of known constants, with the same ReferenceInterpreter methods, accumulation order, axes and epsilon. MatMul retains its scalar reduction order. GELU, Softmax and LayerNorm use the original implementations.
* Share a computation only when its ordered inputs and attributes are identical. Pure deterministic kernels then receive identical values. Neither commutation nor reassociation is used.
* Multiplication on either side by rank-zero positive 1.0 preserves every representable finite value, both zero signs and infinity signs. NaN classification survives. The rank and FP32 bits are checked. A tensor of ones could expand [3] into [2,3].
* ReLU maps every nonpositive value to positive zero, leaves positive values intact and propagates NaNs. A second application cannot change the result under this contract.
* Omit definitions with no path to a requested result. Validation still covers the source. Required binding names remain unchanged.

## Why other shortcuts are absent

Adding positive zero can convert negative zero to positive zero. Multiplication by zero can yield negative zero or a NaN for infinity. Subtracting infinity from itself would also yield NaN. A matrix identity still evaluates off-diagonal products such as zero times infinity. In FP32, (1e20 + -1e20) + 1 gives one while 1e20 + (-1e20 + 1) gives zero. Distribution can introduce overflow before cancellation. For example, multiplying the largest finite value by the sum of 2 and -2 gives zero, while separately multiplying produces opposing infinities. Softmax applied twice to [0,1] changes the probabilities. LayerNorm with nonzero epsilon changes variance even with unit scale and zero bias. There is no fast-math mode.

## Verification

The differential generator uses wrapping 32-bit LCG steps (1664525, 1013904223), seeds 42 through 1041, matrices of widths 1 through 4, scalars, broadcast rows, shared and duplicated operations, multiple outputs and dead branches. It includes subnormals and non-finites. Each graph runs unchanged and under six configurations. The routine subset uses the first 32 seeds. On a value mismatch the full test writes seed, dimensions, schedules, configuration, output and element indices, values and bits under target/opt-failures. The external fixture comparisons retain the original tolerance. See [validation](validation.md).
