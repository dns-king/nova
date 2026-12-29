# Rust-source compilation measurements

How much does removing schedule interpretation save once the numerical kernels
and memory assignments are fixed? The clearest improvement was on a short
mixed activation workload using specialized loops. FFN results varied with
the build, placement and sample. The [full tables](codegen-results.md) include
negative results, compilation stages, allocator controls and extrapolated costs.

## Paired execution

Unrestricted CPU affinity, best-fit workspace, four fresh confirmation sessions.
Times are mean microseconds per call including binding and owned result disposal.
Intervals are for interpreted minus generated time. Each row has its own baseline.

| Build | Case | Interpreted | Generated | Paired 95% interval |
|---|---|---:|---:|---:|
| Generic | Mixed 64 × 32, calls | 16.918 | 15.524 | −0.716 to 3.505 |
| Generic | Mixed 64 × 32, loops | 16.261 | 12.056 | 2.135 to 6.275 |
| AVX2 | Mixed 64 × 32, calls | 10.047 | 8.971 | 0.248 to 1.903 |
| AVX2 | Mixed 64 × 32, loops | 9.719 | 7.346 | 2.231 to 2.515 |
| Generic | Plain FFN 32, calls | 5263 | 5296 | −704 to 638 |
| Generic | Element-wise FFN 32, calls | 4736 | 4618 | −82 to 319 |
| Generic | Epilogue FFN 32, calls | 5000 | 5016 | −409 to 377 |
| AVX2 | Element-wise FFN 32, calls | 4045 | 3939 | 23 to 189 |

Generic mixed loops saved 25.9% of mean interpreter time. A separate
direct comparison in one executable measured 14.655 µs for generated calls
and 11.617 µs for generated loops. The paired interval for the difference
was 2.168 to 3.909 µs across four fresh processes, each using three warm-ups
and twelve alternating pairs of 128 calls. Repeating this control during
other validation gave 16.972 versus 13.330 µs, with an interval of 1.839 to
5.445 µs. The two runs are reported separately. For the element-wise
FFN at length 32 the generic screen instead showed a slowdown from 3.654 to
5.314 ms. Confirmation did not resolve its sign. The unrestricted AVX2 gain
did not reproduce conclusively in either restricted class. Performance cores
gave 3.695 versus 3.695 ms and efficiency cores 7.826 versus 7.892 ms. The
held-out plain generic length 47 favored calls by 389 µs, while its AVX2
comparison had a negative point estimate and crossed zero. No general FFN
acceleration follows. Each length-32 FFN still performs two estimated
37,748,736-FLOP products. This is a transformer component.

## Build costs and scaling

The first generic element-wise FFN package took 332 ms to prepare and 29.737 s
for clean dependency compilation, optimization and linking. Its generated model
was 2,966 bytes. The executable occupied 283,648 bytes. Subsequent identical
requests verified the existing executable. A different unfused FFN at 32 took
2.272 s of Cargo time with warm dependencies. The AVX2 tree started separately
with a 26.483 s build. Linking was not separately observable. Full dependency
trees occupied about 40 MB generic and 44 MB AVX2 during capture, including
intermediate files. They are excluded from executable sizes.

The fixed eight-element Add chain below used one execution function, two scratch
fields and 64 bytes of reusable FP32 capacity. Medians of ten structural
measurements exclude native compilation. One computational instruction is
emitted per Add. Source sizes exclude the shared wire module and wrapper.

| Operations | Lower µs | Emit µs | Model bytes |
|---:|---:|---:|---:|
| 10 | 5.15 | 25.60 | 3392 |
| 100 | 56.60 | 194.15 | 23283 |
| 1000 | 454.30 | 1722.50 | 223084 |
| 4096 | 1595.95 | 7495.45 | 913492 |

Separate native builds use repeated bias with rank-two destinations. Compilation
grew much faster than the number of calls between 100 and 1024. These are
single observations, with other local compilation activity during some builds.

| Elements | Adds | Model bytes | Executable bytes | Cargo s | Screen workspace/generated µs |
|---:|---:|---:|---:|---:|---:|
| 64 | 10 | 3524 | 232448 | 2.49 | 3.940 / 3.723 |
| 256 | 100 | 24909 | 266752 | 3.39 | 106.808 / 106.471 |
| 8 | 512 | 117839 | 421376 | 19.31 | 47.497 / 48.143 |
| 8 | 1024 | 234601 | 613888 | 42.91 | 90.983 / 84.227 |

## Allocation, artifacts and amortization

The isolated allocator build checked generated execution against a control
allocating only the output tensors and result vector. They matched throughout.
At element-wise FFN 32 generated execution requested 49,256 bytes across four
allocations versus 49,640 across six interpreted workspace allocations. Result
payload was 49,152 bytes. Binding used zero allocations and the generated
workspace requested 393,216 bytes in two allocations once. The 1024-step case
requested 136 bytes warm versus 8,632 interpreted, including the same 32-byte
result. No warmed numerical intermediate allocation appeared on this grid.
Higher-rank general broadcast can still allocate indexing metadata.
A separate 32 × 384 constant control requested 49,256 bytes in four allocations
at initialization. Returning it twice used seven allocations and 98,512 bytes.
A single independent alias copy requested 49,184 bytes in three allocations
and averaged 23.95 µs across four batches of 128 (25.07 µs on repeat). This cost is outside the
unique-output FFN results.

The compatibility sweep changed input values without recompilation. Dimension,
constant, kernel, storage strategy, fusion, emitter mode and AVX2 flags each
changed the artifact identity. Equivalent optimized and original element-wise
FFNs reused the same executable. Version and dependency digest changes were
tested at the identity boundary. Corrupted files triggered errors. The generic
length-32 cache validation took 300 ms in the study, including toolchain probes.
A separate execution took 69.2 ms wall time, including 17.6 ms reading, 92 µs
workspace creation and 6.37 ms for first execution. The remaining time includes
process launch, output writing and exit. Repeated launches incur these costs
per call. The in-process estimates exclude them.

The model uses C + N × T. Both paths start with logical compilation, selection
and planning. Interpreted setup adds workspace initialization. Generated setup
adds lowering, emission, package and Cargo time or cache verification, then
generated workspace initialization. The first generic cold estimate uses the
separate clean package and Cargo observation. One-time costs are noisy. With
positive savings D the point crossover is max(1, ceil((Cg − Ci)/D)). Equal warm
times leave only setup cost. A slower generated path cannot repay extra setup
and can lose an initial setup advantage. When the interval spans zero the point
estimate is inconclusive. The mixed loop case gives roughly 669,000 calls with
warm dependencies and 71,000 after a cache hit. The generic element-wise FFN
has no reliable crossover. The tables extrapolate through one million calls
and do not model storage prices, changing CPU state or process launch per call.

## Compiler observations

Separate release diagnostics isolated 54 generated execution bodies in the
generic comparison executable. There were no GraphExecutor, nova_memory or
nova_fusion references in those LLVM bodies. Assembly contained 52 into_dest
references and 12 project references, 289 bounds panic references, 404 packed
adds, two packed multiplies and 47 erfc references. The inspection found no
indirect callq through a register or memory operand and no FMA-family mnemonic
in these bodies. Straight-line calls removed the generic schedule loop. Matrix
selection can still occur in the separately compiled kernel. Constant shapes
do not eliminate all checks. The stack-store pattern found no direct vector
stores to positive RSP offsets here. It does not rule out spills or describe
callee behavior. Static sites are neither dynamic counts nor proof of causation.

## Method and table key

Windows 11 Home 10.0.26300, x86_64-pc-windows-msvc, Intel Core i5-12450H,
Rust and Cargo 1.100.0, generator 0.1.0 over 100a219 with local backend changes.
Release defaults or -Ctarget-feature=+avx2, separate build trees. Generic
preflight detected SSE2, AVX, AVX2 and FMA. No requested contraction. One
inference thread. Windows CPU-set classes and inherited process masks were
checked by the controller. All permits 0–11, performance 0/2/4/6 and efficiency
8–11. Residence, thermals, frequency and power were uncontrolled.

Names encode workload, length or width, chain count (zero for fixed graphs)
and emission mode. Plain, element, post and optimized use the seed-42 FFN with
widths 384/1536, respectively unfused, AddGelu plus AddAdd, both projection
epilogues, and optimized plus element-wise fusion. Tiny uses widths 7/13.
All products use 8 logical lanes, 2 × 16 microtiles, 64 × 128 × 16 M,N,K tiles
and MKN traversal. Bias repeats vector addition. Mixed repeats Add, ReLU, Add,
GELU with element-wise selection. Diamond returns a shared sum and a product
of its activations. Matrix chains two products. Synthetic inputs use the same
seed-42 LCG. Warm tests keep runtime tensors live and pass them via black_box.
Generated modules and interpreted comparators share one process. Deployment
executables are compiled independently and checked element by element.

Three warm-ups per path precede alternating pairs. The interpreter determines
a shared batch targeting 400 µs within 1–1024 calls. Screening has six pairs.
Confirmation has four processes per placement with 12 pairs each, reversing
first path and placement order on alternate sessions. Held-out length 47 appears
only in confirmation timing. The nominal 95% Student intervals use six pair
differences for screening or four session means for confirmation. No outlier
removal or multiple-testing correction. Ratios divide the paired means.
Allocating execution and workspace initialization are separate diagnostics
with three and twelve calls respectively. Criterion covers lowering and emission
separately. Native build measurements include concurrent local compiler activity
and should be treated as approximate. Interpreted and generated timing captures
were run separately from compiler, allocator and diagnostic experiments.

## PowerShell reproduction

Run in a local checkout after acquiring dependencies. Use a fresh output directory
and an idle host. The paired Windows controller uses Python and psutil, and
the independent comparison additionally uses NumPy and CPU PyTorch. The source
backend and generated executable require no Python.

~~~powershell
$root = 'target/replay'
New-Item -ItemType Directory -Path $root
cargo run --offline --release -p nova-codegen --example emit
cargo run --offline --release -p nova-codegen --example compile_ffn
cargo test --offline --locked --release -p nova-codegen -- --include-ignored
cargo run --offline --release -p nova-codegen --example validate_native
cargo run --offline --release -p nova-codegen --example controls
cargo build --offline --release -p nova-codegen --examples
& ./target/release/examples/study.exe native | Set-Content -Encoding utf8 "$root/native.jsonl"
& ./target/release/examples/study.exe avx | Set-Content -Encoding utf8 "$root/avx.jsonl"
& ./target/release/examples/compatibility.exe | Set-Content -Encoding utf8 "$root/compatibility.jsonl"
& ./target/release/examples/native_fixture.exe | Set-Content -Encoding utf8 "$root/fixture-id.txt"
python scripts/aot_validate.py "$root/native.jsonl" --fixture "$root/fixture-id.txt"
python scripts/aot_validate.py "$root/avx.jsonl"
python scripts/aot_capture.py replay-smoke smoke
python scripts/aot_capture.py replay full
python scripts/aot_report.py $root "$root/report.md"
python scripts/aot_inspect.py $root
$env:NOVA_BENCH = 'smoke'
cargo bench --offline -p nova-codegen --bench codegen
$env:NOVA_BENCH = 'full'
cargo bench --offline -p nova-codegen --bench codegen
~~~

The capture controller also accepts build, screen, confirm, heap and code as
sequential stages. A fresh report directory does not reset the local artifact
cache. To measure clean builds use a separate clean checkout with the same
dependencies available offline. Only for a verified cold compile_ffn observation,
save the sum of preparation and Cargo times in microseconds as cold-us.txt in
the report directory to include the cold extrapolation. Build totals appear
only where a fresh measurement exists. Compatibility runs may be cache hits on
subsequent executions. The study captures preceded a decoder refactor to fixed
four-byte chunks and a build lock. Neither changes numerical execution. The
differential suite was repeated on the final decoder.
