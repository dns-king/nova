# CPU placement and automatic vectorization

The faster matrix traversal depended on processor placement. Blocking reduced full workspace FFN latency on every performance-core visit at both lengths. On efficiency cores, IKJ won seven of eight visits at each length, with a clear mean advantage only at length 128. Both kernels benefited substantially from compiler vectorization.

## Standard release build

| Allowed processors | Length | IKJ mean ms | Blocked MKN mean ms | 95% interval for ms saved by MKN |
|---|---:|---:|---:|---:|
| One performance CPU | 32 | 5.54 | 4.63 | 0.39 to 1.43 |
| One efficiency CPU | 32 | 8.52 | 8.81 | −1.11 to 0.54 |
| All | 32 | 6.41 | 5.39 | 0.37 to 1.66 |
| One performance CPU | 128 | 21.17 | 19.18 | 1.32 to 2.67 |
| One efficiency CPU | 128 | 32.86 | 34.66 | −3.14 to −0.46 |
| All | 128 | 24.00 | 20.41 | 2.27 to 4.92 |

The placement interaction compares the MKN saving on a performance core with the corresponding saving on an efficiency core. It was 1.19 ms at length 32 (95% interval 0.06 to 2.33) and 3.80 ms at length 128 (1.83 to 5.77). The direction held with either kernel measured first. The size varied with order. For example at length 32 on performance cores the saving averaged 1.22 ms with IKJ first and 0.60 ms with MKN first.

Both isolated projections favored blocking on the performance cores. The length-32 projections favored IKJ on efficiency cores. The held-out 47×257×769 product showed the same reversal, with blocking saving 0.149 ms on performance cores and costing 0.232 ms on efficiency cores. In the unrestricted runs MKN won all eight FFN blocks at both lengths, while the earlier unrestricted [matrix experiment](matmul-benchmarks.md) was inconclusive on the incremental benefit. The new runs used adjacent pairs and a smaller comparison set. Neither series records scheduler migration, so placement alone cannot explain the earlier uncertainty.

## How much does the compiler already do?

For the two pinned classes and both FFN lengths, disabling the two vectorization passes increased mean latency to 2.96–3.20 times the normal value. For example MKN at length 32 on performance cores rose from 4.63 to 14.34 ms. The disabled build was slower in all eight blocks for every FFN comparison. Even on the one-column control, IKJ on performance cores took 0.0747 ms with passes disabled versus 0.0619 ms normally. That control cannot enter the generated vector loop. The compiler-pass comparison therefore includes effects beyond vector arithmetic.

Use the ordinary optimized release build as the baseline for future kernel comparisons. Include IKJ on efficiency cores and blocked MKN on performance cores, with the other traversal as a control. The evidence is limited to this CPU, compiler and workload set. It does not justify automatic affinity changes or a universal kernel choice.

## What the compiler generated

Stable rustc 1.100.0 on Windows 11 x86_64 generated a vector loop for both the IKJ update in Kernel::into_dest and the shared blocked panel body. The release LLVM IR tests whether the remaining row or panel width is below eight. The main loop handles eight adjacent outputs with two four-lane float multiplies and two four-lane adds. The corresponding assembly contains mulps and addps. The scalar path uses mulss and addss. Independent columns can be processed together while preserving increasing K within each column.

A Cargo workspace wrapper adds only -Cno-vectorize-loops and -Cno-vectorize-slp to nova_kernels. The control IR for the same two bodies contains scalar multiplies and adds and no four-lane equivalents. The control assembly uses scalar FP32 arithmetic in both updates. The IJK oracle, graph executor and other numerical operations keep their regular compiler flags. No native CPU flags, explicit SIMD, reassociation or changes to runtime defaults were introduced.

The ratio disabled/normal measures the combined effect of disabling these passes, including associated unrolling, code layout and optimization changes. It cannot identify the independent contribution of either pass or predict how much explicit SIMD would add. In particular, N = 1 cannot take this vector loop. Differences there are a check on other code generation or timing effects.

## Measurement design

The target was an Intel Core i5-12450H, one application thread, standard Cargo release profile. Windows CPU sets reported four higher-efficiency-class physical cores with two logical processors each and four lower-class cores with one each. The tests use logical CPUs 0, 2, 4 and 6 separately for the performance group and 8, 9, 10 and 11 separately for the efficiency group. The third condition allows all 12. The controller reads back its affinity before spawning each inheriting worker. It does not sample instruction-level residency, reserve the other hardware thread, or control other processes, frequency or temperature.

Eight blocks each use three placement conditions and two builds, for 48 fresh processes. Placement order rotates. Each pin appears twice with opposite build order. The workload order for the projections and FFNs reverses on odd blocks and is tied to core index within each class. For each case one untimed-for-analysis pair precedes four adjacent measured pairs alternating which traversal runs first. In total there are 1,536 measured pairs. No outlier rejection is applied.

* **up32 and up128** multiply the seed-42 FFN input by the 384 by 1536 expansion weights. **down32 and down128** use the actual post-GELU activations and the 1536 by 384 contraction weights.
* **ffn32 and ffn128** time all seven operations using the same best-fit workspace and ordinary owned outputs. Plan construction, workspace setup, reference evaluation, verification and final output destruction are outside the clock.
* **n769** is a held-out 47 by 257 by 769 product with partial tiles. **n1** is a 512 by 64 by 1 negative control. The two extra inputs use deterministic periodic values. All isolated products reuse a checked output slice. Only n1 batches 32 calls per observation.
* **IKJ** traverses full contiguous rows. **MKN** uses the previously screened 64 by 128 by 16 tile in row, reduction, column order. This experiment fixes those choices without further tuning. Both variants overwrite their logical destination. Each worker checks results against IJK after each observation. The report also checks that reference output fingerprints match across processes.

The [measurement tables](placement-results.md) give ratios of means and paired differences. Positive traversal savings favor MKN. Positive compiler savings favor the standard release build. Order columns split the traversal difference according to which ran first. A positive block counts one positive mean difference across four pairs. For the pinned estimates, average the two visits per physical core before computing two-sided Student t intervals across four core means (three degrees of freedom). Class contrasts pair by the order of core visits. Unrestricted intervals use eight block means with seven degrees of freedom. These are exploratory intervals on one processor with few cores and correlated operating conditions. They are unadjusted for multiple comparisons.

## Reproduce in PowerShell

Use Python with psutil and a populated Cargo cache. Choose a fresh directory name under target. The controller requires this four-plus-four topology, the standard Cargo target directory, and no custom compiler flags or wrappers.

~~~powershell
python scripts/placement_capture.py placement-local
python scripts/placement_report.py target/placement-local target/placement-local/results.md
Select-String -Path target/placement-local/*.ll -Pattern 'min.iters.check|fmul <4 x float>|fadd <4 x float>'
Select-String -Path target/placement-local/*.s -Pattern '\b(mulps|addps|mulss|addss)\b'
~~~

The two binaries, their compiler diagnostics, the run order and raw measurements stay in the chosen directory. This experiment extends the [matrix benchmarks](matmul-benchmarks.md) with fixed logical processors and a separate compiler control.
