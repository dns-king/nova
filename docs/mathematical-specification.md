# Mathematical specification

All inputs and outputs use IEEE binary32. Arithmetic follows the build's floating-point environment. Structural errors return Result even when input values are non-finite. NaNs and infinities are valid data. There is no saturation or automatic replacement. Repeatability assumes unchanged binaries, platform, inputs and floating-point settings. Transcendental rounding, signed zeros and NaN payloads may differ across platforms.

## Tensors and broadcasting

For rank r and positive extents d, element count is ∏ dᵢ, stride sᵢ = ∏_{j>i} dⱼ and offset = Σᵢ indexᵢ sᵢ. Indices are zero-based and strictly below each extent. Empty products equal one and empty sums equal zero. Thus [] stores one scalar at offset zero. Reshape preserves the count and flat order.

Align shapes at the right, treating missing dimensions as one. Each pair must agree or contain one. The larger extent is the output dimension. Each singleton input coordinate stays zero. For example [2,1,4] and [1,3,1] produce [2,3,4]. [2,3] and [2] conflict on the last axis.

- **Add** computes Yᵢ = Aᵢ + Bᵢ after logical broadcasting.
- **Multiply** computes Yᵢ = Aᵢ Bᵢ after the same mapping.
- **Matmul** maps [M,K] and [K,N] to [M,N]. For each row i and column j start at FP32 +0, then add Aᵢₖ Bₖⱼ in increasing k from 0 through K−1. Products and sums are FP32. Cancellation and overflow are possible. The same ordinary IEEE rules apply to add and multiply, including NaN for zero times infinity.

## Activations

**ReLU** returns +0 for x ≤ 0 and x otherwise. NaN propagates, −∞ maps to zero and +∞ remains +∞.

**GELU** is x(1 + erf(x/√2))/2. Compute x erfc(−x/√2)/2 in binary64 using libm and round once to FP32. This exact-form identity avoids cancellation in the negative tail. The function still has rounding error. Large finite positive inputs approach identity and very negative results can underflow to signed zero. The continuous limits are −0 at −∞ and +∞ at +∞. NaN propagates.

## Reductions

Both require positive rank and preserve shape.

**Softmax** fixes every coordinate except axis a, with 0 ≤ a < rank. For each slice compute m = max x, wᵢ = exp(xᵢ − m), yᵢ = wᵢ / Σⱼ wⱼ. Subtraction, exponential and sum use binary64. For finite values the maximum contributes one and no exponential exceeds one. Tiny probabilities may round to zero. A −∞ entry contributes zero if a finite maximum exists. Any NaN, any +∞ or an entirely −∞ slice makes the denominator NaN and the entire slice NaN.

**Layer normalization** fixes all but the final axis of width D. Both γ and β must have shape [D]. For each row compute μ = Σ xᵢ / D, then population variance v = Σ (xᵢ − μ)² / D in a second pass. Return γᵢ (xᵢ − μ) / √(v + ε) + βᵢ. FP32 ε must be finite and positive, with default 1e−5. Centered binary64 statistics avoid subtracting large raw moments. The affine expression also uses binary64 before conversion. Constant finite rows with finite parameters yield β. Non-finite row data makes statistics unusable and produces NaNs throughout that row. Non-finite affine values follow IEEE arithmetic at their own coordinates.

## Validation

For finite outputs accept |actual − expected| ≤ 1e−5 + 1e−4 |expected|. Rust tests match NaN only with NaN and infinities only with the same sign. Relative error is zero for matching zeros and infinite for a nonzero value against zero. The finite JSON cases store shapes, FP32 samples, outputs, epsilon and axis together. NumPy uses math.erf and binary64 reduction statistics. PyTorch uses its native CPU FP32 operations with exact-form GELU. The reference libraries can reorder sums. Absolute tolerance matters near zero.
