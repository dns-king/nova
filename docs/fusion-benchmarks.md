# Fusion experiments

Which materializations are worth eliminating? On this laptop, combining AddGelu
and AddAdd was the most consistent way to reduce latency in the primary FFN
comparison. Applying post-operations at both final matrix stores saved more
scratch but often increased latency. [Complete measurements](fusion-results.md)
retain separate baselines for each comparison, including unfavorable results.

## Matched workspace comparisons

Unrestricted, length 32, best fit, 8 logical lanes, 2 × 16 microtile, MKN.
Each comparison uses fresh measurements of the same unfused graph. Times are
means in ms. The interval estimates unfused minus candidate time.

| Build | Fusion | Unfused | Fused | Saving 95% interval |
|---|---|---:|---:|---:|
| Generic | Element-wise | 3.615 | 3.412 | 0.081 to 0.324 |
| Generic | Both projection epilogues | 4.714 | 5.237 | −0.862 to −0.184 |
| AVX2 | Element-wise | 2.688 | 2.560 | 0.015 to 0.241 |
| AVX2 | Both projection epilogues | 3.428 | 3.876 | −0.612 to −0.284 |

For generic element-wise fusion, means fell by 3.0%, 7.0%, 5.6% and 7.8% at
lengths 1, 8, 32 and 128. The held-out length 47 saved 7.2% generic and 9.2%
AVX2. At 32 the performance-core comparison favored element-wise fusion on
generic but was inconclusive on AVX2. Efficiency cores showed the reverse
confidence pattern. The two epilogues together slowed k8 across both classes
and both builds. With register blocking alone, generic unrestricted execution
instead improved from 7.659 to 6.977 ms. Generic n8 on efficiency cores reversed
direction between sessions. The mean timings of different pairs vary widely,
including between screening and confirmation. Only compare within pairs.

## Storage and allocation

The graph computes H = GELU(X W1 + b1), then LayerNorm(((H W2) + b2) + X).
At length 32 both matrix products still require an estimated 37,748,736 FLOPs
each. The logical program has seven computational dispatches and six
intermediates. The table uses **bytes** from validated schedules. Inclusive peak
and best-fit scratch capacity happen to agree for these cases. The independently
owned 49,152-byte result is excluded. Input and parameter payloads are borrowed.

| Choice | Composition | Dispatches | Intermediates | Cumulative | Peak | Workspace | Ideal read + write avoided |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | Original | 7 | 6 | 737280 | 393216 | 393216 | 0 |
| gelu | AddGelu | 6 | 5 | 540672 | 393216 | 393216 | 393216 |
| adds | AddAdd | 6 | 5 | 688128 | 393216 | 393216 | 98304 |
| element | Both element-wise pairs | 5 | 4 | 491520 | 393216 | 393216 | 491520 |
| bias1 | First projection bias | 6 | 5 | 540672 | 393216 | 393216 | 393216 |
| proj1 | BiasGelu | 5 | 4 | 344064 | 245760 | 245760 | 786432 |
| proj2 | BiasResidual | 5 | 4 | 638976 | 393216 | 393216 | 196608 |
| norm | AddNorm | 6 | 5 | 688128 | 393216 | 393216 | 98304 |
| all | BiasGelu and BiasResidual | 3 | 2 | 245760 | 245760 | 245760 | 983040 |

Both epilogues eliminate 57.1% of dispatches and 66.7% of intermediate bytes.
Scratch drops 37.5%. Both element-wise pairs eliminate 28.6% of dispatches and
33.3% of intermediate bytes but the first product must coexist with the hidden
activation. Both plans need two buffers. Modeled traffic counts one read and
one write per eliminated byte. It excludes [partial panel updates, fringe
accesses and residual recomputation](fused-kernels.md). AddNorm incurs 24,576
extra additions at length 32. No extra row scratch or packed weights are used.
These measures do not estimate process memory or measured DRAM transfers.

Separate stats_alloc runs recorded 31 allocations requesting 788,476 bytes
for allocating execution, 19 requesting 542,316 for element-wise fusion and
13 requesting 296,348 with both epilogues. Warm workspaces used six requests
in all three cases, respectively 49,656, 49,640 and 49,624 bytes including
outputs and metadata. No intermediate FP32 allocation was necessary. Physical
schedules additionally retained 2,752 bytes for element-wise or 2,560 bytes
for both epilogues beyond the logical plan, excluding memory plans. The control
checks balanced frees after dropping returned values.

## Isolated effects

On generic [32,1536] workspace inputs the six-pair screen measured AddRelu
220 to 66 µs, AddGelu 624 to 528 µs, AddAdd 423 to 80 µs and MulAdd 650 to
131 µs. Allocating AddGelu took 733 versus 583 µs. The fused paths also use
simpler suffix indexing, so traversal elimination alone cannot explain the
difference. In the complete generic FFN allocating screen at 32, element-wise
fusion took 7.991 versus 8.729 ms. The two-epilogue allocating comparison was
inconclusive. The isolated AddNorm choice in the workspace FFN was also
inconclusive.

For the first 32 × 384 × 1536 projection the generic workspace screen compared
three candidates with ordinary MatMul, Add and GELU. Separate post-processing
with AddGelu was inconclusive (3.652 to 3.713 ms). Bias at the final store
followed by GELU took 3.907 versus 3.355 ms. Full BiasGelu took 3.207 versus
2.859 ms. See the p rows for both projections. Each uses post for element-wise
fusion, bias for bias only and full for the complete epilogue.
[Assembly evidence](fused-kernels.md) shows additional code and stack references
but cannot identify the cause of latency differences.

In the shared test two copies of x+x feed separate returned activations.
Without optimization generic means were 520 and 496 µs for plain and fused
execution. CSE left one shared Add, blocking both matches. The resulting 483
and 481 µs comparison was inconclusive. The none case returns a single Add.
Optimization time is outside these comparisons.

## Preparation and break-even

Setup starts from the same compiled logical schedule. Base includes best-fit
planning and workspace creation. Fused also includes discovery, selection and
physical construction. Totals include teardown. Separate phase measurements
are diagnostics and need not sum to those totals. Each case has 20 alternating
setup pairs. At length 32 generic element-wise setup cost 73.815 versus 63.495
µs. Its extra 10.320 µs is below the 202.675 µs point estimate of warm savings.
Both generic and AVX2 give a point crossover of one call. For generic all,
setup was lower (67.255 versus 95.520 µs) but execution cost 523 µs more.

The [totals](fusion-results.md#modeled-totals-in-ms-basefused) use C + N × T
for 1, 10, 100, 1,000 and 10,000 calls. For positive warm savings D the point
crossover is max(1, ceil((C_fused − C_base)/D)). Equal warm times leave only
the setup difference. Slower execution never amortizes extra setup and can
erase a setup advantage. Uncertain rows do not establish profitability.
Setup uncertainty, persistent storage and changing timing regimes limit the model.

## Protocol

Windows 11 Home 10.0.26300 x86-64, Intel Core i5-12450H, Rust and Cargo
1.100.0, local fusion changes over 6f1f73d. One application thread, release
defaults, separate default and -Ctarget-feature=+avx2 builds. Host detection
found SSE2, AVX, AVX2 and FMA. The generic executable checks support before
AVX2 execution. No fast math or requested FMA. Windows CPU sets identified two
efficiency classes. The controller sets and verifies its mask before launching
each inheriting worker. All permits 0–11, performance permits 0,2,4,6 and
efficiency permits 8–11. This does not measure actual core residence,
temperature, power state or frequency.

The primary k8 uses 64 × 128 × 16 M,N,K tiles. k4 changes logical width to
four. n8 uses MNK and 4 × 16. reg uses the k8 microtile without cache tiling.
FFNs reuse seed 42, hidden width 384 and intermediate width 1536. Standalone
projections use the same LCG seed with unit-scale samples. Element tests use
unit-scale data and 0.01-scale trailing operands. Each pair checks exact
reference parity outside timing, then warms each path twice. Each timed block
includes binding, owned returns and their destruction. The base warm estimate
sets a shared batch size targeting 300 µs, bounded to 1–256 calls.

Screening uses six alternating pairs per choice. Confirmation uses two fresh
sessions of ten alternating pairs, starting in opposite orders and reversing
placement order. Length 47 appears only in confirmation. Ratios divide means
and saving percentages are 100 × (1 − fused/base). Zero denominators yield
n/a. Nominal two-sided 95% Student intervals use paired differences within
one build, kernel, shape, mode and placement. A second interval treats the two session means as the independent observations
(one degree of freedom). At length 32 the generic element-wise savings remain
positive under that check (151 to 254 µs), while AVX2 element-wise and both
two-epilogue estimates become inconclusive across sessions. The placement
comparisons above use pair intervals. The break-even evidence column requires
both intervals to exclude zero for a directional label.
Pair intervals treat pairs as independent, with no multiplicity correction.
Autocorrelation, short samples and uncontrolled system load can make them
optimistic. No outlier removal. Criterion is a separate regression check. Full mode automatically compared
overlapping cases to the earlier smoke run and flagged nine slowdowns, including
both base and fused paths. The code was the same. These cross-run changes
illustrate timing variability and are separate from the paired estimates.

## PowerShell reproduction

Use a fresh directory under target for each capture. Run from the workspace
root after acquiring dependencies. The Windows controller uses Python and
psutil. Keep external compiler overrides clear. The report can be generated
locally without overwriting the saved measurements.

~~~powershell
cargo run --offline --release -p nova-runtime --example fusion
$env:NOVA_BENCH = 'smoke'
cargo bench --offline -p nova-runtime --bench fusion
$env:NOVA_BENCH = 'full'
cargo bench --offline -p nova-runtime --bench fusion
python scripts/fusion_capture.py replay full
cargo build --offline --locked --release -p nova-runtime --example fusion_heap
& ./target/release/examples/fusion_heap.exe | Set-Content -Encoding utf8 target/replay/heap.jsonl
python scripts/fusion_codegen.py target/replay
python scripts/fusion_report.py target/replay target/replay/results.md
~~~

The controller also accepts build, smoke, screen, confirm, setup and code in
that order. Raw JSON lines include candidate decisions, order by session and
pair index, batch sizes, storage and paired times. Sidecars retain CPU classes,
requested and effective masks and flags. Run allocation controls separately.
See [validation](validation.md#physical-execution) for correctness commands.
