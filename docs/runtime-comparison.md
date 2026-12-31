# CPU inference with pretrained MiniLM

## Warm text to vector

Mean milliseconds on one Intel Core i5-12450H. The suffix gives the NOVA compute worker count. External processes request four threads. Load and first eight-token inference are separate from all warm columns. A dash marks an unmeasured combination.

| Implementation | Load | First 8 | 8 | 13 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| allocating-1 | 234.15 | 17.36 | 13.16 | — | — | 46.35 | — | 255.96 | 1436.16 |
| materialized-1 | 224.40 | 13.46 | 13.18 | 21.77 | 25.44 | 47.66 | 102.03 | 236.32 | 1404.88 |
| dense-1 | 238.26 | 15.55 | 14.60 | — | — | 50.39 | — | 246.70 | 1296.51 |
| row-only-1 | 240.45 | 13.98 | 12.06 | — | — | 44.33 | — | 194.96 | 848.23 |
| combined-1 | 247.63 | 13.61 | 13.06 | 21.96 | 26.16 | 48.83 | 87.62 | 210.43 | 925.88 |
| combined-4 | 235.67 | 8.76 | 7.02 | 7.38 | 8.47 | 13.97 | 26.37 | 55.67 | 126.72 |
| candle | 283.50 | 8.19 | 7.12 | 7.43 | 8.87 | 11.69 | 26.04 | 51.56 | 120.53 |
| controlled | 284.77 | 9.97 | 6.44 | 7.69 | 8.73 | 11.50 | 25.15 | 50.34 | 114.53 |
| torch | 85.51 | 36.32 | 12.39 | 13.46 | 14.26 | 18.53 | 28.48 | 47.10 | 90.92 |

![Comparison of four lengths](minilm.svg)

### What changed latency

* Four workers reduced combined NOVA latency across all seven lengths. At 32 tokens the paired reduction was 34.86 ms (95% interval 26.31 to 43.41). At 256 the observed ratio of serial to parallel means reached 7.31. This exceeds worker count. Hybrid-core placement, frequency and cache behavior were uncontrolled. The experiment cannot attribute that ratio to thread scaling alone.
* Against Candle the four-worker NOVA difference at 32 tokens was +2.28 ms (1.35 to 3.22). Intervals included zero at all other lengths, including 256 (+6.19 ms, −0.08 to 12.46). ControlledF32 was faster at 32, 128 and 256, inconclusive elsewhere. NOVA was faster than the Python eager path from eight through 64 tokens, with only a narrow interval margin at 64. PyTorch was faster at 128 and 256. At 256 the difference was +35.80 ms (29.87 to 41.73).
* In serial execution, changing allocating to static unfused execution reduced the 128-token mean by 19.65 ms (8.74 to 30.56). The other three intervals included zero. Adding traditional fusion alone reduced latency clearly only at 256. Adding row-wise attention to dense fusion saved 36.26 ms at 128 and 370.64 ms at 256. The two shorter comparisons were inconclusive. Row-only serial execution had a lower observed mean than combined serial execution at all four shared lengths in this four-call comparison. The [256-token follow-up](#repeated-requests-at-256-tokens) found no clear winner across repeated requests.
* Generated serial Rust at eight tokens reproduced the compiled six-layer hidden output exactly. One uncached run took 0.45 ms to emit, 246.64 ms to prepare and 16.84 s to compile during other build activity. A separate cache hit took 170.89 ms to prepare and averaged 11.62 ms over eight warm encoder calls after a 13.46 ms first call. This diagnostic excludes text preparation, input loading and pooling. It cannot establish a speedup.

### Costs before and inside a call

The default runtime took 235.67 ms on average to initialize. Reading, configuration and hashing took 117.98 ms, tokenizer setup 46.83 ms, weight validation and conversion 64.57 ms (including 42.41 ms for transposed weights), and executor creation 0.25 ms. Destruction of temporary buffers and other setup account for the balance. Graph construction, compilation, fusion, memory planning and reservation together averaged 0.33 ms at eight tokens and 0.94 ms at 256 when changing shapes. Five processes produced 35 misses and 175 hits including warmups per primary NOVA configuration.

At 256 tokens four-worker NOVA averaged 0.46 ms tokenizing, 5.41 ms gathering and normalizing inputs and building the mask, 120.72 ms in the encoder and 0.06 ms pooling and normalizing. The encoder accounted for roughly 95% of warm latency. At eight tokens it occupied 6.74 of 7.02 ms. The profiles include timers and leave some orchestration outside the component sums.

## Complete six-layer memory

BestFit FP32 workspace in bytes. Columns are serial except ×4. The final column measures savings from switching only attention on the dense-fused schedule. Negative values indicate an increase.

| Tokens | Unfused | Dense | Rows only | Combined | Combined ×4 | Dense → combined |
|---|---|---|---|---|---|---|
| 8 | 147,456 | 89,088 | 147,488 | 98,336 | 98,432 | -10.38% |
| 32 | 589,824 | 393,216 | 589,952 | 393,344 | 393,728 | -0.03% |
| 128 | 2,359,296 | 2,949,120 | 2,359,808 | 1,573,376 | 1,574,912 | 46.65% |
| 256 | 7,864,320 | 10,616,832 | 4,719,616 | 3,146,752 | 3,149,824 | 70.36% |

The 256-token dense schedule materializes 12 × 256 × 256 FP32 scores (3,145,728 bytes per such tensor). The combined serial schedule reserves a 1,024-byte row, or 4,096 bytes for four workers. These rows are included in workspace. Changing lifetimes and buffer assignment determines the total. The six layers reuse storage. At 256, the serial saving is 7,470,080 bytes, or 7.41% of weights plus workspace. The short-length cases show that smaller attention temporaries need not shrink a full plan.

The model retains 90,261,504 FP32 bytes. The tokenizer file is 466,247 bytes. Its heap footprint is not separately measured. There are 236 shared graph nodes (88 bytes each for the inline node structures) and 236 plan slots. The 128-byte plan header excludes heap arrays, shapes, edges, names, reference counts and physical metadata. Each 256 × 384 hidden tensor costs 393,216 bytes. Gather temporarily holds a sum and normalized input. Execution uses the normalized input, 1,024 bytes of additive mask, workspace and a separately owned 393,216-byte final hidden tensor. Each returned sentence vector owns 1,536 numerical bytes. Pooling uses binary64 accumulation. These figures exclude container overhead and do not sum to process RSS. Dynamic rows in the CSV report zero reserved workspace and hypothetical planner peak, not measured live heap.

The [separate Windows working-set trace](../studies/minilm/results/memory.csv) sampled after load and each pair of calls. It covered 40 calls at eight tokens, five repetitions of lengths 8, 128, 16 and 256 with two calls each, then 40 more calls at eight. All 99 hits and 21 misses matched the one-plan policy. Post-load RSS was 103,669,760 bytes with a 197,054,464-byte process high-water mark. It was 104,435,712 after the initial block, 108,789,760 after alternating and 105,590,784 at the end. The last block returned to a 98,432-byte workspace. No sustained growth appeared within this bounded probe. OS sampling cannot prove absence of leaks or attribute individual allocations.

## Measurement contract

The [local harness](../studies/minilm/bench.py) ran on an Intel Core i5-12450H with four performance and four efficiency cores, twelve logical CPUs, 16 GB single-channel RAM, Windows 11 x64 build 26300. Generic stable Rust 1.100.0, LLVM 23.1.5, MSVC target, Cargo release, no custom target flags or automatic tuning. Default OS placement across all logical processors. No fixed core residency, frequency control or isolation from background OS work. No simultaneous benchmark processes.

All implementations used the [same pinned FP32 model](pretrained-inference.md), batch one and identical deterministic text. The verified lengths include special tokens. Every row has zero padding, so actual and padded tokens/s coincide. One repeated sentence per length isolates shape cost and cache reuse. It does not represent a traffic distribution. The three secondary serial schedules cover 8, 32, 128 and 256. Seven shapes were tested for the other configurations. The [numerical validation](embedding-validation.md) includes each benchmark sentence.

Five process blocks rotated the nine configurations by two positions each block. Each process loaded the model once and traversed lengths in ascending order. One first call per length and a further warmup were excluded from four timed calls. Only the eight-token first call is the first inference of that process. Later first calls are transitions to new shapes. NOVA's first calls include plan setup. Timed calls hit the retained plan. No shape buckets or reused embeddings. Length and within-process order are confounded, and rotation only partially balances thermal and cache effects.

* Warm latency starts with a string and ends with an owned CPU sentence vector. NOVA includes tokenization, gathering, six layers, pooling, normalization, session handoff, counters and return. The encoder sub-timer covers binding, workspace or dynamic execution and owned hidden output inside the worker. It excludes tokenization, gather, embedding normalization and sentence postprocessing. No external encoder-only ratios are inferred.
* VECTRA uses the process adapter at revision `cca9baece46d68531b9fb63e1ab9106ae16fc631`, Candle 0.11.1 and one library embed call per text. ControlledF32 is the optional controlled backend. Both processes request four Rayon threads. PyTorch 2.11 CPU uses four intra-op and one inter-op threads, eager Transformers 5.8.0, FP32 and a Python list return. Tokenizer parallelism is off, OMP and MKL are set to four and OpenBLAS to one. Worker requests do not guarantee equal scheduling. Python object creation, library pooling and instrumentation differ. These are comparisons of complete implementations.
* [Cold measurements](../studies/minilm/results/cold.csv) start at runtime construction, with potentially warm filesystem caches. They exclude imports, executable startup and text file parsing. NOVA reads and validates all weights. VECTRA maps the checkpoint. PyTorch uses meta initialization and assigned CPU tensors with lazy page access and skips fingerprinting. Load costs therefore have different boundaries. Transpose time includes decoding and checking the linear weights and is nested within validation and conversion. The wall column includes startup, all lengths, output and shutdown. Workload sizes vary, so process wall times cannot be compared directly.
* [Latency](../studies/minilm/results/latency.csv) uses 20 warm samples per configuration and shape. Median uses the center pair and p90/p95 use nearest ranks 18 and 19. Tail estimates are descriptive. Throughput is the reciprocal of mean service time. [Per-session data](../studies/minilm/results/sessions.csv) retain individual warm samples. [Paired differences](../studies/minilm/results/paired.csv) use the mean of the five within-block differences, A minus B in ms, with a two-sided 95% Student interval using 2.776445 times sample SD divided by √5. Ratio is the quotient of means. These are exploratory, unadjusted intervals with four degrees of freedom. The independent units are processes, not individual calls.

See [reproduction instructions](reproducibility.md) for the smoke, quick and full commands and figure regeneration.

## Repeated requests at 256 tokens

**Combined fusion saved 1.50 MiB of workspace. The latency ranking remained uncertain.** This follow-up used the same pinned MiniLM checkpoint and Intel Core i5-12450H as the multi-length study above. Each fresh process ran one policy at batch one with one NOVA compute worker and saw only the 256-token input.

The [controlled protocol](benchmarking.md#controlled-minilm-run) used 12 balanced blocks of four processes. Each process made 22 calls. After excluding the first inference and one additional warmup, we retained all 960 calls. All 48 processes recorded one plan miss and 21 hits. A separate check found bit-identical 384-coordinate FP32 embeddings across all four policies.

### Latency and workspace

Each latency is the mean text-to-owned-vector time in milliseconds. The column headings refer to retained calls. The primary window was 11–20. Workspace excludes weights, owned outputs and other process memory.

| Policy | 1–4 | 2–4 | 1–20 | 11–20 | Planned bytes | MiB |
|---|---:|---:|---:|---:|---:|---:|
| M · `materialized` | 992.69 | 1097.09 | 1288.33 | 1362.74 | 7,864,320 | 7.500 |
| D · `dense` | 815.17 | 886.96 | 1155.65 | 1242.58 | 10,616,832 | 10.125 |
| R · `row-only` | 468.44 | 476.14 | 793.68 | 872.82 | 4,719,616 | 4.501 |
| C · `combined` | 460.13 | 465.92 | 821.30 | 920.07 | 3,146,752 | 3.001 |

Combined alone fit a 4 MiB workspace cap. Both combined and row-only fit 5 MiB. The 1,572,864-byte saving compares combined with row-only. The 70.36% saving in the multi-length study compares combined with dense fusion.

![Mean text-to-vector latency by retained call across 12 blocks. All four policies slow down during the early calls.](minilm-256.svg)

### Paired differences

Positive C−R favors row-only. Negative D−M favors dense fusion over unfused materialized attention. Each cell gives the mean difference in ms and its paired 95% interval. Only C−R over calls 11–20 was the primary endpoint. All other intervals are exploratory.

| Calls | C−R | D−M | Interaction (C−R)−(D−M) |
|---|---:|---:|---:|
| 11–20 | 47.25 [−29.31, 123.81] | −120.16 [−141.28, −99.05] | 167.41 [89.84, 244.98] |
| 1–20 | 27.62 [−12.12, 67.35] | −132.68 [−149.99, −115.36] | 160.29 [110.42, 210.17] |
| 2–4 | −10.22 [−86.16, 65.72] | −210.13 [−285.18, −135.07] | 199.91 [99.89, 299.93] |
| 1–4 | −8.31 [−70.57, 53.95] | −177.52 [−241.98, −113.05] | 169.21 [82.15, 256.27] |

Row-only had lower late latency in eight of 12 blocks. The late C−R differences had a sample SD of 120.49 ms. Block 10 contributed the largest difference (+403.02 ms) and passed every validity check. Leaving out one block at a time gave means from +14.91 ms (omitting block 10) to +53.63 ms. All blocks remain in the estimate.

The early and late estimates favored different policies. The direct paired change in C−R from calls 1–4 to calls 11–20 was **+55.56 ms [−51.99, 163.11]**. The data establish neither a ranking reversal nor equivalence. The trace shows substantial drift, so the late window should not be interpreted as a demonstrated steady state.

The interaction measures how much the effect of adding dense fusion changes when attention runs row by row. Dense fusion reduced latency with materialized attention. With row-wise attention, the estimated effect was less favorable and its direction remained uncertain. The positive interaction alone cannot establish opposite effects.

### Comparison with the original run

The [original five paired sessions](../studies/minilm/results/sessions.csv) reached 256 tokens after shorter lengths. The follow-up started at 256 tokens in every process. We calculated the two sets of intervals separately.

| Retained calls | Original C−R in ms [95% interval] | Follow-up C−R in ms [95% interval] |
|---|---:|---:|
| 1–4 | 77.65 [62.00, 93.30] | −8.31 [−70.57, 53.95] |
| 2–4 | −5.67 [−37.07, 25.72] | −10.22 [−86.16, 65.72] |

The original 77.65 ms advantage describes that four-call window. The follow-up did not reproduce a clear advantage. The two protocols cannot isolate a hardware cause for the difference.
