# CPU reference validation and benchmark environment

## Verification

The [README commands](../README.md) passed formatting, all-target workspace checking, debug and release tests, Clippy with warnings denied, release build, rustdoc without dependencies, the release example and benchmark compilation. The locked offline test run also passed.

| Suite | Debug | Release | Locked offline debug |
|---|---:|---:|---:|
| [Storage](../crates/nova-core/tests/storage.rs) | 4/4 | 4/4 | 4/4 |
| [Numerics](../crates/nova-reference/tests/numerics.rs) | 10/10 | 10/10 | 10/10 |

Tests cover scalar and higher-rank construction, byte and product overflow, checked indexing, reshape storage reuse, broadcast expansion, identity properties across 25 matrix shapes, fixed accumulation order, activations, non-finite propagation, strided softmax, population normalization, invalid inputs and repeatable block execution.

The release example used [32,384] input and output, width 1536 and 1,182,336 parameters. The weighted checksum Σ (i+1)yᵢ in FP64 was −5440.254943517 with zero non-finite outputs. Its final single forward call took 62.1862 ms. Use repeated measurements below for latency estimates.

## Independent validation

[Fixture export](../crates/nova-reference/examples/fixtures.rs) generated 27 finite JSON cases (20,191 bytes) under target. [Python validation](../scripts/validate.py) reloaded identical FP32 arrays, including the [3,4] block with intermediate width 7. NumPy 2.4.4 and PyTorch 2.11.0+cpu each passed all cases at atol 1e−5 and rtol 1e−4. Non-finite semantics are tested in Rust separately.

| Operation | Cases per library | NumPy max abs | NumPy max rel | PyTorch max abs | PyTorch max rel |
|---|---:|---:|---:|---:|---:|
| Add | 4 | 0 | 0 | 0 | 0 |
| Multiply | 4 | 0 | 0 | 0 | 0 |
| Matmul | 3 | 2.3841858e−7 | 1.3288978e−5 | 2.3841858e−7 | 1.3288978e−5 |
| ReLU | 3 | 0 | 0 | 0 | 0 |
| GELU | 3 | 9.1787031e−17 | 0.018789638 | 2.3841858e−7 | ∞ |
| Softmax | 6 | 0 | 0 | 5.9604645e−8 | 2.5044101e−7 |
| Layer normalization | 3 | 0 | 0 | 2.3841858e−7 | 2.3155381e−7 |
| Feed-forward | 1 | 8.9406967e−8 | 1.740604e−6 | 1.1920929e−7 | 9.8382233e−7 |

At x = −8 PyTorch returned zero while NOVA returned −4.9767683e−15 via erfc. This yields infinite relative error against zero and passes the absolute tolerance. Maxima in each column can occur at different elements.

## Benchmark environment

Windows 11 Home 10.0.26300, Intel Core i5-12450H (8 cores, 12 logical processors), x86_64-pc-windows-msvc, rustc 1.100.0 (0ef1bc386), LLVM 23.1.5, Cargo 1.100.0 (3acc79c0c). The optimized bench profile used default flags with no RUSTFLAGS, encoded Rust flags or profile environment overrides. One application thread, default Windows scheduling. No Git revision was available for this run.

After a first sweep overlapping development checks, the final offline run followed compilation and validation. All 9 smoke workloads and all 43 full workloads completed. The smoke FFN/1 console estimate was 3.1231 ms. The [protocol](benchmarking.md) defines seed 42, workload shapes, sampling, timing boundaries and reproduction. Criterion extended collection beyond the nominal target for slow cases. All full rows had 20 samples.

| Sequence | Mean ms | Median ms | Mean 95% CI ms |
|---:|---:|---:|---:|
| 1 | 2.885 | 2.792 | 2.726–3.100 |
| 8 | 22.369 | 22.297 | 21.867–22.881 |
| 32 | 109.957 | 105.785 | 100.656–119.551 |
| 128 | 341.369 | 341.558 | 331.816–350.440 |

The [full table](results.md) includes logical bytes, throughput and both transformer projections. At sequence 32, the first projection averaged 42.316 ms (0.8921 effective GFLOP/s) and the second 41.727 ms (0.9047 effective GFLOP/s). Independent operator timings need not sum to end-to-end latency.

For sequence 32, parameters and input require 4,778,496 logical bytes, final output 49,152 bytes, and six intermediate outputs total 737,280 bytes across the call. These are calculated storage volumes. Peak memory, hardware counters, thermal conditions, affinity history and bandwidth were not measured.

## Limitations

The reference covers owned FP32 data, positive dimensions, matrix-only matmul and last-axis layer normalization. Cross-platform bitwise equivalence is unverified. Independent checks use small fixtures, and timing variability limits conclusions from a single laptop sweep. No speedup is claimed.

## Graph equivalence

The four-crate workspace passed 30 tests in debug, release and locked offline debug configurations. The 16 graph-specific tests include malformed internal graphs, transactional insertion, a 10,000-operation chain, exact IR rendering, checked accounting, strict bindings and a diamond dispatch trace. The trace observes a single execution of the common sum.

The [release parity test](../crates/nova-runtime/tests/execution.rs) matched every finite FP32 bit, including the sign of zero. NaNs match only other NaNs. The [3,4] block with width 7 and all four [S,384] blocks with width 1536 (S = 1, 8, 32, 128) had maximum absolute error zero. Debug tests use smaller widths for the four sequence lengths. The graph example reproduced the checksum −5440.254943517 with zero non-finite values.

The [graph fixture replay](../crates/nova-runtime/examples/graph_fixtures.rs) reads the eager export, checks bitwise parity and writes separate graph results. Both exports passed all 27 cases against NumPy and CPU PyTorch with the same per-operation maxima shown above. Run the [README commands](../README.md) from the workspace root. The [graph timing experiment](graph-benchmarks.md) uses fresh eager runs.

## Optimized graph equivalence

The [strict comparison suite](numerical-semantics.md) passed 1,000 generated graphs under six configurations in release mode. Both graph optimization and [execution-only plan selection](plan-selection.md) were tested. Across 12,000 comparisons there were zero finite bit mismatches, zero signed-zero mismatches, zero infinity mismatches and zero NaN classification mismatches. Maximum absolute and relative errors on comparable finite and nonzero finite values respectively were both zero. The mixed example matched exactly with weighted checksum 198931.233653627.

For each of 27 eager fixtures, the optimized replay duplicates the final operation, adds scalar-one products and returns two independently owned equivalent results. For the 26 non-FFN fixtures it also constructs a constant-only version. All 80 outputs matched eager execution exactly and passed NumPy 2.4.4 and CPU PyTorch 2.11.0 at the original tolerances. Both external maximum absolute errors were 2.3841858e-7. NumPy GELU reached 0.01879 relative error near zero. PyTorch GELU included a zero reference with nonzero output, giving unbounded relative error within the absolute tolerance. The independent comparisons do not establish exact cross-library equality.

~~~powershell
cargo test --offline --release -p nova-opt --test differential -- --include-ignored
cargo run --offline --release -p nova-reference --example fixtures
cargo run --offline --release -p nova-opt --example optimized_fixtures
python scripts/validate.py target/optimized-fixtures.json
~~~

## Workspace equivalence

The pre-refactor release fixture export and the new allocating export were byte-identical. All three workspace strategies matched all 27 eager cases. The exported best-fit results also passed NumPy and CPU PyTorch at unchanged tolerances. The FFN 32 weighted checksum was -5440.254943517 with zero maximum absolute error against allocating execution.

Each seed in the 1,000-graph differential sweep now also compares three workspace assignments for each of the original schedule, full strict optimizer schedule and execution-only selected schedule. All 9,000 additional comparisons passed separately in debug and release. They use the same bitwise and NaN-class contract, including output count and shape. Prepared outputs are materialized before comparison. Tests exercise early and late outputs, repeated operands, cross-plan misuse, undersized budgets, nonfinite inputs, retained outputs, stable allocation addresses and capacities, poisoned buffers and recovery from binding and injected destination shape errors.

~~~powershell
cargo run --offline --release -p nova-reference --example fixtures
cargo run --offline --release -p nova-runtime --example workspace_fixtures
python scripts/validate.py target/workspace-fixtures.json
cargo test --offline --release -p nova-opt --test differential -- --include-ignored
cargo test --offline -p nova-memory -- --nocapture
~~~

The [memory experiments](memory-benchmarks.md) report structural and allocator checks separately.

## Strict matrix kernels

The original IJK function remains the oracle. The [alternatives](matmul-kernels.md) are checked on 1,000 deterministic matrix cases (seeds 42 through 1041), independently varied tile boundaries, irregular products and all eight FFN projections. Tests reconstruct the panels, mutate the original right operand, compare each output bit except for NaN payloads, and guard the destination tail. Cancellation, signed zeros, zero times infinity, extreme magnitudes, subnormals and bad shapes or budgets have dedicated checks. A runtime test poisons storage and switches inputs and kernels on the same plan.

The graph differential suite retains the original optimizer controls. Each additional stateless kernel runs original, strict optimized and prepared schedules, each allocating and with three workspace assignments. The 1,000-seed release run passed 36,000 additional graph comparisons, including output restoration. Matrix and FFN checks reported zero discrepancies. For matching finite results maximum absolute error was zero, as was relative error wherever the reference was nonzero. Existing external eager, graph and workspace exports passed NumPy and CPU PyTorch under the original tolerances. These external exports use the reference path. The alternative paths are verified against that path in Rust.

~~~powershell
cargo test --offline --release -p nova-kernels -- --include-ignored
cargo test --offline --release -p nova-opt --test differential -- --include-ignored
cargo run --offline --release -p nova-runtime --example memory_heap -- matrices
~~~

See [matrix experiments](matmul-benchmarks.md) for the allocation controls and timing boundaries.

## Vector and microtile checks

The [vector suite](simd-kernels.md) checks seeds 42 through 1041, unaligned logical starts, guarded destinations, poisoned prefixes and packed panel tails. Each generated case compares IKJ, blocking, both logical vector widths, one register layout, hierarchical traversal and packed execution with IJK under both outer orders. The special cases exercise all twelve layouts and split K into single-element panels. The first two terms −1 and (1+ε)(1−ε), with ε equal to FP32 machine epsilon, produce positive zero after separate rounding. Fusing the second multiply and addition would yield −ε². The suite also checks cancellation, subnormals, signed zeros, infinity signs, NaN classification and zero times infinity.

The full graph sweep retains all original seeds and adds 64 larger graphs (2000 through 2063) to exercise full vectors on shared operands. Each of five new selections runs original, optimized and prepared schedules under allocating execution and three scratch policies. The separate FFN checker runs all 42 stateless configurations over all four lengths using both original and optimized schedules, allocating and best-fit workspaces, plus twelve packed configurations directly. Rust comparisons require exact bits except for NaN payloads. The external NumPy and CPU PyTorch checks remain independent reference-path checks with unchanged tolerances.

~~~powershell
cargo test --offline --locked --release -p nova-kernels -- --include-ignored
cargo test --offline --locked --release -p nova-opt --test differential -- --include-ignored
cargo run --offline --release -p nova-runtime --example vector_study -- check
cargo run --offline --release -p nova-runtime --example memory_heap -- matrices
~~~

## Physical execution

The [fusion suite](../crates/nova-runtime/tests/fusion.rs) checks 1,040 deterministic
cases against original reference execution. It compares allocating and workspace
results before and after fusion across original, optimized and prepared plans,
including output restoration. On the original graphs it accepted AddRelu 83,
AddGelu 80, AddAdd 160, MulAdd 80, Bias 480, BiasRelu 80, BiasGelu 80,
BiasResidual 80 and AddNorm 80 times. A graph may contain multiple groups.
The suite requires coverage of all nine patterns. Failures of numerical parity
write reproduction data under ignored target/fusion-failures.

The [final-store tests](../crates/nova-kernels/tests/epilogues.rs) cover both
logical widths, all microtiles, both cache orders, odd tails, K values
3, 4, 5, 8 and 9 with BK 4, cancellation, special values and a product that
would change under contraction. Workspace tests cover poisoned storage, failed
dispatch recovery, delayed operands, identity checks and retained outputs.
The [study](fusion-benchmarks.md) checks every measured pair before timing.
Independent Python validation covers the original reference paths.

~~~powershell
cargo test --offline --locked --release -p nova-runtime --test fusion -- --include-ignored --nocapture
cargo test --offline --locked --release -p nova-kernels --test epilogues
~~~

## Native generation

[Source and deployment checks](../crates/nova-codegen/tests/generation.rs)
exercise deterministic regeneration, graph-local identity, literal escaping,
fixed shape broadcasting, signed zero and nonfinite data, binding errors, budgets,
incompatible epilogues, alias restoration, moved executables and modified cache files.
The deployment test needs a local toolchain and is opt-in.

The [batched differential](../crates/nova-codegen/examples/validate_native.rs)
uses seeds 0 through 1039 with the existing LCG convention. It validates two
emissions per mode against each other, and compares reference, ordinary workspace
and selected workspace execution. The first 100 distinct graphs compile together
as 200 modules with independent program storage. Coverage includes all seven
primitives and all six stateless products. Accepted groups on compiled graphs
were ten per pattern except MulAdd, which had six after optimizer sharing.
Each module checks exact shape and element parity, invalid bindings, independent
workspaces, retained outputs and backing storage stability. Reproduction inputs,
expected outputs, sources, settings and schedules remain in the local batch
directory. Mismatches include a flat index and both bit patterns.

The native external comparison reads actual executable output files. NumPy
2.4.4 and PyTorch 2.11.0+cpu each passed 29 generic outputs including individual
primitives, a constant affine parameter, odd shapes and small and full FFNs.
Each also passed four AVX2 outputs. Maximum absolute errors were 3.58e-6
generic and below 3e-6 AVX2. The tolerance remains 1e-5 + 1e-4 × abs(reference).
These checks complement exact internal comparisons.

~~~powershell
cargo test --offline --release --locked -p nova-codegen -- --include-ignored
cargo run --offline --release -p nova-codegen --example validate_native
~~~

See the [capture commands](codegen-benchmarks.md) to reproduce independent
validation and generated code inspection.

## Parallel execution

Partition tests include excess workers, odd tails, invalid policies, maximal
extents and 1,000 randomized weighted plans. Five scheduling configurations
at four worker counts and 64 cases each give 1,280 differential cases.
Checks use FP32 bits including signed zero and infinity sign, accepting
NaNs by class. A bounded shared-pool test uses four callers with independent
poisoned workspaces and checks retained outputs across 32 calls each.

The native example compares actual compiled serial and parallel FFNs at
lengths 1, 8, 32, 47 and 128 with elementwise fusion and also checks
projection epilogues at 32. It verifies artifact separation, cache hits
and identical results with one and four workers. The separate AVX2 command
is for compatible hosts. Independent NumPy and PyTorch fixtures check the
serial baseline with tolerances. Parallel comparisons use the Rust baseline.

~~~powershell
cargo test --workspace --offline --locked
cargo test --workspace --offline --release -- --include-ignored
cargo run --offline --release -p nova-parallel --example parallel_matmul
cargo run --offline --release -p nova-runtime --example parallel_ffn
cargo run --offline --release -p nova-codegen --example parallel_native -- full
cargo run --offline --release -p nova-codegen --example parallel_native -- avx2
~~~

See [parallel benchmarks](parallel-benchmarks.md) for allocation and timing controls.

## Tuning and reuse

The tuning tests prepare 64 deterministic matrix and shared-output chain
fixtures with 16 candidate visits each. They compare repeated calls and
retained outputs against direct execution, including signed zero, infinities,
NaNs and large opposite signs. All six matrix kernel families are visited.
The live study separately validates projection fusion on complete FFNs.

Other tests cover declared worker capacity, unknown metadata, invalid kernels,
threshold aliases, resource ceilings, exact rejection, ridge stability,
seeded ordering, halving rounds, failed observations, Pareto dominance and
the confirmation threshold. A checkpoint test pauses after three trials,
resumes with the original history and checks stale, damaged, incompatible
and completed records.

~~~powershell
cargo test --offline --locked -p nova-tune
cargo run --offline --release -p nova-tune --example replay
cargo bench --offline -p nova-tune --bench tuning
~~~

See [tuning experiments](tuning-benchmarks.md) for fresh evaluations,
processor placement and generated-program checks.
