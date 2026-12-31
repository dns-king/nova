# Static transformer encoders on CPU

`nova-transformer` builds symbolic inference graphs for one batch of
contiguous FP32 hidden states. The examples use synthetic parameters.
The layer stack starts at hidden states and stops at hidden states. It has
no checkpoint dependency. The [pretrained runtime](pretrained-inference.md) wraps this stack with tokenization, embedding lookup, pooling and normalization.

## Layout and mathematics

For sequence length S, hidden width D, H heads, head width d = D/H and
intermediate width F, the standard example uses D = 384, H = 12, d = 32,
F = 1536 and epsilon = 1e-5. All dimensions are positive, D is divisible
by H and epsilon must be positive and finite. Shape products and byte layouts
are checked. The high-level builder accepts 1–32 layers and caps its
conservative shape-based payload estimate at 1 GiB. Workspace limits apply
separately. Shapes are static, parameters are runtime inputs.

| Value | Shape | Definition |
|---|---|---|
| x, mask | [S,D], [S] | Initial states and additive key offsets |
| Q, K, V | [S,D] each | X W + b for each projection |
| Scores | [H,S,S] | Sum of Q[i,h d+r] × K[j,h d+r] over r |
| Scaled, masked | [H,S,S] | Scores × scalar, then add mask[j] |
| P | [H,S,S] | Stable softmax on axis 2 |
| C | [S,D] | C[i,h d+r] = sum of P[h,i,j] × V[j,h d+r] over j |
| O | [S,D] | C Wo + bo |
| Y | [S,D] | LayerNorm(X + O, gamma1, beta1) |
| U | [S,F] | GELU(Y W1 + b1) |
| Z | [S,D] | U W2 + b2 |
| Result | [S,D] | LayerNorm(Y + Z, gamma2, beta2) |

Layer i uses names `l{i}.wq`, `wk`, `wv`, `wo` with the same prefix
and [D,D] orientation. Corresponding bq, bk, bv and bo have shape [D].
w1 and w2 have shapes [D,F] and [F,D], b1 and b2 have shapes [F] and [D].
Both gamma and beta pairs have shape [D]. Each layer binds 1,774,464
parameters in the standard configuration. The graph owns a scalar scale
per layer. No weight is embedded in the generated source.

Call `EncoderConfig::build` and use the handles in `Encoder::layers` in
`STAGES` order to compile requested outputs. Index 11 is the final state.
`attention_graph` accepts projected q, k, v and mask for isolated tests.
`eager` returns the last layer's twelve diagnostic tensors. It uses explicit
allocating operations independent of graph execution. The compiled stack
passes the first result directly into the next layer. Borrowed bindings can
be replaced on subsequent calls. Only requested outputs survive the call.

### Exact numerical contract

Head boundaries are implicit. No key transpose or separate head copy is
needed. Both products start at FP32 positive zero and accumulate in
increasing reduction index without reassociation. Scale is
`1.0f32 / (d as f32).sqrt()`. Scaling and mask addition round separately.
Softmax takes the FP32 row maximum, computes differences, exponential,
sum and division in binary64, then rounds probabilities to FP32 before
multiplying every value. GELU uses the existing exact-form binary64 erfc
implementation. Post-residual normalization uses two-pass binary64
population statistics. Dropout is disabled.

`padding(S, valid)` sets the valid prefix to zero and the rest to negative
infinity. Arbitrary [S] additive offsets are also legal. A finite maximum
makes a negative-infinity key's probability zero. Completely masked rows,
NaN logits and positive-infinity maxima produce NaN probabilities.
Even a masked value participates in multiplication, so zero times
infinity can produce NaN. A key mask does not suppress padded queries.
There is no causal mask. See [strict semantics](numerical-semantics.md).

## Compilation and storage

The inspectable sequence is AttentionScores → Mul → Add → Softmax →
AttentionContext. The head attribute participates in printing, inference,
replay and common subexpression identity. Histograms count both operations.
Attention FLOPs count two operations per multiply-accumulate, separate from
MatMul. Constant folding conservatively leaves attention symbolic. Prepared
selection accounts for each reduction length.

`Config::all().with_attention()` explicitly enables the row-wise pattern.
`Config::all()` retains earlier patterns. Selection follows operand zero
and checks identical head counts, scalar right multiplier, [S] right
addend, final softmax axis and matching value width. A different structure
does not match. Disabled, requested, shared, shape and overlap checks
protect the graph. The five-node match runs before MulAdd. Q, K, scale,
mask and V remain live until the context step. The physical schedule
retains the five original IDs. Requested intermediates force materialization.

The strict kernel reuses one FP32 row for masked scores and rounded
probabilities. It overwrites a score only after computing the full
denominator. The destination accumulates context directly in key order.
The arithmetic remains quadratic. This is neither a tiled online softmax
nor a linear-time attention algorithm.

`MemoryPlan::new` reserves one row. `MemoryPlan::with_workers` reserves
4 × S × min(S,W) bytes for W partitions, taking the maximum across
sequential groups. Statistics include that separate reservation in
workspace and peak. Ordinary buffer assignments exclude the auxiliary
array. A workspace is bound to its exact plan. The allocator checks
the complete FP32 payload limit up front. The allocating physical runner
uses one temporary row. In a workspace, the existing pool recursively
splits complete query ranges, output and scratch into disjoint slices.
The effective worker count is capped by the pool, queries and reserved
rows. Below the pool's minimum work threshold the kernel runs directly.
Materialized attention products remain serial. Other operations use their
existing dispatch rules.

Generated Calls emit the logical products or the same strict kernel.
The extra buffer, static head literals, physical pattern, source and
dependency fingerprints contribute to artifact identity. Generated input
checking is retained. Runtime pool size is supplied to the parallel driver.
Earlier tuner records are invalidated by the existing build fingerprint.
No tuning policy participates in this experiment.

## Validation

Fixture seed 42 advances the wrapping 32-bit LCG with multiplier 1664525
and increment 1013904223 in graph input order. The high 24 bits map to
[−1,1). Matrix weights scale by sqrt(3 / input width), biases and beta
by 0.01, gamma by 0.01 around one. The last floor(S/5) keys are masked.
Layer parameters occupy distinct segments of this stream. Generated
artifacts were checked with both seeds 43 and 42.

Internal comparisons require exact shapes and non-NaN FP32 bits including
zero and infinity signs, with NaNs compared by classification. Tests cover
irregular widths, exceptional logits and values, shared and requested
intermediates, workspace failures, rebinding, parallel repetition and
two layers. The eight-token standard one- and two-layer examples both
reserved 98,432 bytes with four workers. This excludes model parameters.

[Independent errors](encoder-validation.csv) use NumPy 2.4.4 and CPU
PyTorch 2.11.0 on the same exported FP32 arrays at S = 1, 13, 37, 59, 73,
127. Twelve stages per shape and library gave 144 comparisons. No mismatch
exceeded 0.0001 + 0.0001 × |external value| and no non-finite class differed.
Maximum absolute errors over all stages were 6.92e−6 and 7.16e−6 or less,
respectively. Maximum final errors were 3.82e−6 and 3.58e−6 or less.
Relative errors use max(|NOVA|, 1e−12) in the denominator and reached
0.285 near zero. The absolute criterion matters there. External reduction
orders differ. These tolerances apply only to the independent comparison.

## Measured CPU results

Windows 11, i5-12450H, 12 eligible logical processors, unrestricted mask
4095, generic stable Rust 1.100 release x86_64-pc-windows-msvc. No added
target flags or placement changes. Five sequential fresh processes used
the same fixture and rotated strategy order, reversing odd sessions.
Each interpreted case validated, warmed up and timed eight calls including
binding, independent output production and drop. The eager baseline
materializes diagnostics and drops all except the result. The generated
child driver reports an eight-call average after the first call. Its output
is checked outside timing. Process launch, file I/O, compilation and
workspace setup are excluded. Generated block means cannot provide
individual call tails.

The materialized baseline uses existing fusions, best-fit workspace and
the hierarchical kernel with eight lanes, 2 × 16 microtile, 64 × 128 × 16
cache tile and Mkn order. Row-wise adds just the attention pattern.
Parallel runs use a reusable Tiles pool, grain 2 and minimum work 1,024.
The row kernel counts 2 × S² × D units for dispatch. Dense attention
projections cost 4 × S × D² multiply-accumulates, the feed-forward
projections 2 × S × D × F and both attention products 2 × S² × D.
These are analytical counts.

Mean elapsed milliseconds, batch one. Attention starts from projected
inputs. The encoder includes all projections and both residual blocks.

| Tokens | Attention materialized | Attention row | Attention row 4 workers | Encoder materialized | Encoder row | Encoder row 4 workers |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0031 | 0.0018 | 0.0022 | 0.379 | 0.505 | 0.738 |
| 8 | 0.0678 | 0.0279 | 0.0403 | 1.917 | 2.047 | 1.080 |
| 32 | 0.846 | 0.426 | 0.307 | 7.661 | 6.233 | 3.142 |
| 64 | 5.704 | 2.840 | 1.122 | 30.606 | 26.585 | 10.445 |
| 128 | 24.577 | 10.338 | 4.236 | 65.388 | 57.544 | 21.381 |

![Complete encoder comparison](encoder-latency.svg)

Serial attention improved in every session at each primary length.
Four workers cost more at eight tokens, gave mixed evidence at 32 and
improved attention at 64 and 128 in all five sessions. Parallel encoder
execution also changes projection scheduling. Its gain cannot be assigned
to attention alone.

At 64 tokens the serial encoder difference was −4.02 ms with approximate
95% interval [−5.83, −2.21]. At 128 it was −7.84 ms [−33.45, +17.76]
and only two sessions improved. Without other fusions, the 128-token
row-only comparison improved by 21.43 ms [13.66, 29.20]. Intervals use paired process means with t multiplier 2.776 and
four degrees of freedom. These are small-sample descriptive intervals,
without multiple-comparison correction. Speed ratios average per-process
baseline/candidate. Deltas use candidate minus baseline.

Generated serial row execution at 128 averaged 33.31 ms against 57.54 ms
interpreted, improving in all five sessions (difference interval −38.13 to
−10.34 ms). No other generated contrast excluded zero. Different binaries,
driver timing granularity, scheduling and run order limit attribution.
[Generation costs](encoder-generation.csv) separate lowering/emission,
build preparation and compilation in ns. Compilation ranged from 1.68 to
19.58 seconds with dependency build reuse. No artifact hit was used for
that table. No frequency, temperature, residency or bandwidth was measured.

### Memory and operator costs

| S | One score tensor B | Serial row B | Materialized encoder B | Combined encoder B | Saved B |
|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 4 | 10,800 | 12,292 | −1,492 |
| 8 | 3,072 | 32 | 89,088 | 98,336 | −9,248 |
| 32 | 49,152 | 128 | 393,216 | 393,344 | −128 |
| 64 | 196,608 | 256 | 1,081,344 | 786,688 | 294,656 |
| 128 | 786,432 | 512 | 2,162,688 | 1,573,376 | 589,312 |
| 256 | 3,145,728 | 1,024 | 7,471,104 | 3,146,752 | 4,324,352 |
| 512 | 12,582,912 | 2,048 | 27,525,120 | 6,293,504 | 21,231,616 |
| 1024 | 50,331,648 | 4,096 | 105,381,888 | 12,587,008 | 92,794,880 |

One score tensor costs 4 H S² bytes. In isolation two materialized buffers
coexist, so at S = 128 the attention plan falls from 1,572,864 to 512 bytes.
Total encoder workspace falls 27.25%. At shorter lengths, changes in
best-fit buffer availability can outweigh the saving. The 127-to-128
discontinuity reflects buffer sizes and reuse. [Memory plans](encoder-memory.csv)
separate parameter, input, returned output, logical and physical cumulative
intermediate bytes, transient peak including auxiliary storage and total
reservation. The graph also owns a four-byte scalar. Cumulative values
count successive writes and cannot be added to the reservation. These
are planned FP32 bytes. Process memory was not measured. Above 128 only
attention at 256 and 512 was timed in a [two-call diagnostic](encoder-extended.csv).
The 1024 result is analytical planning only.

A separate serial [heap probe](encoder-allocations.csv) counts requested
bytes and allocation events during one warmed call. At S = 128 combined
encoder execution requested 197,224 bytes in six allocations including
the 196,608-byte output. The already allocated workspace is excluded.

[Operator profiles](encoder-profile.csv) average five separate instrumented
calls per case. Binding and output allocation/collection times repeat on
each row and should be counted once. Fractions use summed physical dispatch
time only. For the serial combined encoder the two feed-forward groups
including GELU accounted for 64.3% at one token and 56.4% at 128.
Row attention rose from 0.3% to 18.0%. Materialized attention took 36.1%
at 128. The four-worker combined profile there attributed 49.3% to
feed-forward and 20.0% to attention. Dispatch timing cannot separate a
fused group's components. Profiles come from one diagnostic process.

[Latency](encoder-latency.csv), [process results](encoder-sessions.csv)
and [paired differences](encoder-paired.csv) include eager, allocating graph,
reference workspace, hierarchical unfused (dense), existing fusions (legacy),
attention alone (row), both (combined), native dense and native combined.
Setup columns in the session table use ns. Graph build, compile and optional
optimizer timings repeat across strategies within a workload. Optimization
was validated separately and excluded from benchmark schedules.

## Reproduction in PowerShell

Use PowerShell 7 from the workspace root with cached locked dependencies.
The optional
Python comparison requires local NumPy and CPU PyTorch. Generated packages,
raw samples and fixture files stay under target. Preserve existing raw
results before rerunning into the same directory.

```powershell
cargo build --release --offline --locked -p nova-transformer --examples
target/release/examples/encoder.exe
target/release/examples/encoder.exe 2
target/release/examples/encoder_export.exe
python -B scripts/validate_encoder.py
target/release/examples/encoder_native.exe
foreach ($m in 'smoke','quick','memory') {
    target/release/examples/encoder_bench.exe $m > "target/encoder/$m.jsonl"
}
foreach ($i in 0..4) {
    target/release/examples/encoder_bench.exe full $i > "target/encoder/full-$i.jsonl"
}
foreach ($m in 'extended','profile') {
    target/release/examples/encoder_bench.exe $m > "target/encoder/$m.jsonl"
}
target/release/examples/encoder_allocations.exe > docs/encoder-allocations.csv
python -X utf8 scripts/encoder_report.py
```

To redraw the figure from the supplied latency CSV alone, run
`python -X utf8 scripts/encoder_report.py --chart`.
