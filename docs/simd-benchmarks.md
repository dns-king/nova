# SIMD and register blocking experiments

## Findings

On this Intel Core i5-12450H, register blocking within cache tiles improved several workloads over the existing automatically vectorized kernels. The source-level vector update by itself was less consistent. At length 32, the generic workspace FFN took **6.49 ms versus 8.22 ms** for its independently selected baseline, a 21.0% reduction. For the AVX2 build the corresponding difference was inconclusive. See [all measurements](simd-results.md), [instruction evidence](cpu-features.md) and [kernel design](simd-kernels.md).

### Complete FFN with best-fit scratch

The comparison fixes the existing and new candidates with the lowest screening scores in each build. Ratios divide the existing mean by the new mean. Positive savings favor the candidate. Each row uses independent confirmation data.

| Build | Length | IJK ms | Existing ms | Candidate ms | Ratio | Paired saving 95% interval ms |
|---|---:|---:|---:|---:|---:|---:|
| Generic | 1 | 2.015 | 0.434 | 0.353 | 1.23 | 0.019 to 0.142 |
| Generic | 8 | 15.18 | 2.322 | 1.643 | 1.41 | 0.558 to 0.801 |
| Generic | 32 | 64.96 | 8.218 | 6.493 | 1.27 | 0.304 to 3.145 |
| Generic | 128 | 191.1 | 28.965 | 20.820 | 1.39 | 5.176 to 11.116 |
| AVX2 | 1 | 2.069 | 0.353 | 0.434 | 0.81 | −0.168 to 0.005 |
| AVX2 | 8 | 15.74 | 1.641 | 1.477 | 1.11 | −0.469 to 0.796 |
| AVX2 | 32 | 55.43 | 5.480 | 5.340 | 1.03 | −1.480 to 1.760 |
| AVX2 | 128 | 158.5 | 16.261 | 12.354 | 1.32 | −0.348 to 8.161 |

Generic compares MNK with k8-2-16. AVX2 compares MKN with n8-4-16. Each is a fixed choice across lengths, so another baseline may win an individual shape. At length one the generic IKJ mean was 0.336 ms and there were too few rows for even a two-row microtile. Generic length-32 savings averaged 1.17 ms when the control ran first and 2.28 ms in the opposite order. AVX2 savings changed sign (−0.185 and +0.465 ms). These results support keeping selection explicit.

### Separating traversal, vector width and tiling

On the unrestricted 32×384 by 384×1536 expansion, generic IJK took 19.090 ms, IKJ 2.537 ms and MNK 2.167 ms. Explicit four- and eight-lane updates took 2.441 and 2.471 ms. The generic eight-lane 2×16 register-only kernel took 2.669 ms. Combining it with MKN reduced the mean to 1.422 ms or 26.55 effective GFLOPS. This is 1.52× over MNK. The FP32 column group still used XMM instructions in this build.

For the same shape with AVX2 enabled, IKJ averaged 1.990 ms and MKN 1.345 ms. The explicit eight-lane update took 2.073 ms. Register-only 4×16 took 1.624 ms and combining it with MKN took 0.950 ms (39.74 effective GFLOPS). The selected MNK variant took 0.978 ms. In the separate native diagnostic, 4×16 MKN took 0.884 ms. Disabling LLVM's two vectorizers in the generic kernel crate gave 8.704 ms for IKJ and 2.697 ms for explicit eight-lane updates. These build comparisons are descriptive. Flags can change multiple loops, bounds checks and instruction scheduling. They cannot isolate a pure hardware width effect.

The irregular holdouts also benefited in mean latency. Generic k8-2-16 measured 0.425 and 0.594 ms on 53×191×521 and 13×513×1031 versus 0.730 and 0.944 ms for MNK. The AVX2 n8-4-16 means were 0.318 and 0.440 ms versus 0.474 and 0.740 ms for MKN. In contrast, the AVX2 N = 1 control took 0.243 ms for the eight-lane update versus 0.025 ms for IJK. This path has no full vector. The measurements cannot establish why the tail was slow.

The full generic Criterion grid covered 32 distinct shapes in 360 cases. With M = 8 and K = 384, the combined 2×16 MKN kernel averaged 239, 217 and 231 µs at N = 383, 384 and 385. Near 512 the corresponding means were 341, 269 and 290 µs. Near 1536 they were 869, 839 and 855 µs. The exact multiples had the lowest means in these three triplets. Width also changes row stride and arithmetic volume, so these observations do not isolate tail overhead.

### Processor placement

On the expansion, generic MKN saved 219 µs against IKJ on performance cores (interval 6 to 432 µs) and 165 µs on efficiency cores (−366 to 695 µs). The earlier [placement study](cpu-placement.md) found a reversal. The present experiment did not clearly reproduce that reversal. With AVX2, MKN saved 534 and 827 µs respectively, with positive intervals in both groups.

On performance cores the 4×16 MKN microtile lost 256 µs to 2×16 in the generic build and gained 149 µs with AVX2. The direction of the means also changed on efficiency cores, with wider intervals spanning zero. For AVX2 the eight-lane contiguous update saved 316 µs against four lanes on efficiency cores (156 to 476 µs). On performance cores the interval included zero. The combined AVX2 4×16 MKN variant reached 45.38 GFLOPS on performance cores versus 15.05 on efficiency cores. Its ratio to ordinary MKN was 1.71 and 1.01 respectively. Unrestricted execution gave 1.42. It would obscure this difference if used alone.

### Operation timing and setup

The separate allocating diagnostics at length 32 attributed 97.47% of generic IJK operation time to MatMul. For k8-2-16 this fell to 78.14%. GELU averaged 645 µs and the first bias addition 409 µs. AVX2 IJK started at 97.22% and n8-4-16 reached 66.86%, with GELU at 555 µs and the first addition at 319 µs. Materialization in the separately observed allocating executor averaged 3.83 and 1.85 µs for the respective candidates. No profiler runs in the graph latency paths.

Using p from the matching allocating IJK profile and S from the summed projection durations, 1 / ((1−p) + p/S) predicts 7.83× generic and 10.94× AVX2. The corresponding measured allocating graph ratios were 8.12× and 10.58×. Best-fit workspace ratios were 10.00× and 10.38×. These speedups divide IJK time by candidate time. The incremental comparisons above use an optimized control instead. Allocation, graph execution and different timing regimes limit the model.

Two unpadded snapshots retain 4,718,592 additional payload bytes plus two 104-byte descriptors on this host. At length 32 the generic setup means were 230 µs to create and drop a workspace and 1.850 ms to pack and drop both weights. The corresponding AVX2 means were 242 µs and 2.504 ms. Separate clock-free inner operations in the end control gave generic direct 2×16 MKN means of 3.865 ms unpacked and 3.961 ms packed. The AVX2 4×16 means were 2.834 and 2.958 ms. Including preparation raised the packed times to 6.347 and 4.748 ms. Packing did not pay for itself in these warm length-32 comparisons. Setup controls ran in a different timing regime and overlapped some validation work. Compare only matched variants in the same series.

| Length | Best-fit capacity B | Warm requests | Warm bytes | Intermediate FP32 requests |
|---|---:|---:|---:|---:|
| 1 | 12,288 | 6 | 2,040 | 0 |
| 8 | 98,304 | 6 | 12,792 | 0 |
| 32 | 393,216 | 6 | 49,656 | 0 |
| 128 | 1,572,864 | 6 | 197,112 | 0 |

The separate [allocation controls](memory-benchmarks.md) explained the warm calls with a binding vector, two result containers and one owned Tensor with its dimensions and strides. Both builds matched IJK for IKJ, both old blocked orders, both explicit row widths and register, MKN and MNK variants for four-lane 2×8 and eight-lane 2×16 and 4×16. All three workspace strategies were checked. The allocating path still made 31 requests per FFN. The supplied-destination packed expansion at length 32 also matched the zero-request control. This does not imply zero allocations for a complete FFN.

## Protocol and table key

* Windows 11 build 26300, x86_64 Intel Core i5-12450H, one application thread. Rust and Cargo 1.100.0, release defaults, source ace553e plus the local vector implementation, tests and drivers. See [compiler configurations and object sizes](cpu-features.md). No historical samples were combined with these runs.
* Shapes use M-K-N. Matrices use the upper 24 bits of the seed-42 wrapping generator with multiplier 1664525 and increment 1013904223, scaled to [−1,1). The FFN uses the existing seed-42 Block generator and model scaling. Each candidate within a comparison receives identical operands. Isolated projection inputs use the same shapes as the FFN but independent values.
* Labels v4 and v8 are contiguous updates. For r, k and n the suffix gives logical width, MR and NR. The prefixes mean register-only, MKN hierarchical and MNK hierarchical. All cache tiles use BM 64, BN 128, BK 16. Prefix pr means a packed MKN microkernel. In the full generic Criterion grid reg, cache and warm use eight lanes and 2×16. Cold includes packing, execution and snapshot drop. Alloc-prefixed rows include an owned output.
* Screening in each primary build compared 42 choices on three shapes, one warm-up and four observations each (630 calls plus reference checks). Select the lowest geometric mean of the three medians independently for the old optimized group and the new combined group. Keep both winning row sizes, both outer orders, the two contiguous updates, matching register-only and packed controls. No production selection uses these scores.
* Confirmation uses fresh samples on six shapes including two new holdouts fixed before screening, the previous 47×257×769 holdout and a one-column negative control. Each build and placement uses four fresh workers. The Windows CPU set API groups physical cores by efficiency class. Sessions 0–3 use logical processors 0, 2, 4, 6 individually or 8, 9, 10, 11 individually. The controller reads back each mask before launching the inheriting process. All permits 0–11. Actual scheduling, power and frequency were unobserved. Native and vectorizer-disabled comparisons use all only, with IKJ as a fixed diagnostic control. FFNs use all only in the generic and AVX2 builds.
* One warm-up sweep precedes four rounds. Order rotates by session and reverses each round. Odd sessions reverse shape or length order. Each comparison pairs samples within the same round with intervening variants possible. The N = 1 product batches 16 calls. Other kernel and FFN execution observations use one call. Destination creation checks and kernel dispatch are timed. Input generation, reference checks, preparation and final owned result destruction are outside warm execution. Timings retain all sessions.
* Means and medians cover the 16 observations. Two-sided 95% Student intervals use four session means and three degrees of freedom. Positive savings mean the named control took longer. Order columns partition those savings by relative position. Incremental tables compare specific stages. Positive sessions count favorable session means. Ratios are baseline/candidate, reductions are 100 × (1−candidate/baseline). Effective GFLOPS use 2MKN divided by elapsed nanoseconds, with 4M×384×1536 for the two FFN projections together. These are conventional operation counts. Intervals are exploratory, with few sessions, core differences confounded with session order and no multiple-comparison correction.
* Workspace and alloc are uninstrumented whole graph timings. Direct rows in the FFN table retain internal operation clocks as a diagnostic. The independent setup table removes those clocks. Warm and cold compare direct allocating MKN with its packed version, excluding or including preparation. Newws includes schedule compilation, best-fit planning, creation, execution and local teardown. Setup rows measure creation and destruction separately. The operation diagnostic uses two measured calls after one warm-up per session. Materialize comes from a separate allocating run and is absent for packed calls.
* The generic Criterion grid uses ten flat samples with 15 ms warm-up and 20 ms smoke or 45 ms full sampling target. Large cases extend sampling. Criterion intervals are its own mean estimates. Use this grid for shape coverage. The paired runs are the main evidence for relative performance.

## PowerShell reproduction

Use a fresh directory, the Windows CPU topology above, Python 3.11+ with psutil and populated Cargo cache. The initial dependency acquisition can use cargo fetch --locked. All measurements run locally. The build step checks the generic binary before compiling for AVX2 and skips no requested modes on this host. Native binaries must remain on the host where compiled.

~~~powershell
cargo run --offline --locked --release -p nova-kernels --example simd
python scripts/vector_capture.py vector-local build
python scripts/vector_capture.py vector-local screen
python scripts/vector_capture.py vector-local confirm
python scripts/vector_capture.py vector-local ffn
python scripts/vector_capture.py vector-local profile
python scripts/vector_capture.py vector-local end
python scripts/vector_capture.py vector-local check
python scripts/vector_codegen.py target/vector-local
cargo run --offline --locked --release -p nova-runtime --example memory_heap -- matrices
foreach ($mode in 'smoke','full') {
    $env:NOVA_BENCH = $mode
    $env:CRITERION_HOME = (New-Item -ItemType Directory "target/vector-local/$mode").FullName
    cargo bench --offline --locked -p nova-kernels --bench simd
}
Remove-Item Env:CRITERION_HOME
python scripts/vector_report.py target/vector-local target/vector-local/results.md
~~~

The Python controller retains the fixed confirmation list and refuses to overwrite CSV captures. Stage logs and raw samples belong under target. Allow several minutes for the full grid plus compilation. For the numerical checks see [validation](validation.md).
