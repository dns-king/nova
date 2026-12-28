# CPU matrix multiplication experiments

## What changed the FFN latency?

The largest repeatable improvement came from traversing contiguous output columns. At sequence length 32 an allocating diagnostic attributed 97.41% of summed operation time to the two matrix products. In independent sessions the workspace FFN with IKJ took 7.67 ms on average against 50.08 ms for IJK. Blocking helped both isolated projections at this size, but the additional end-to-end benefit over IKJ was uncertain. See the [complete tables](matmul-results.md) for individual sessions, confidence intervals, throughput and unfavorable cases.

| Sequence | Workspace IJK ms | IKJ ms | MKN ms | MNK ms | MKN speedup¹ |
|---|---:|---:|---:|---:|---:|
| 1 | 1.895 | 0.341 | 0.338 | 0.449 | 5.61× |
| 8 | 13.631 | 2.311 | 2.184 | 2.250 | 6.24× |
| 32 | 50.078 | 7.668 | 7.458 | 7.312 | 6.71× |
| 128 | 211.324 | 31.466 | 30.118 | 29.656 | 7.02× |

¹ Speedup is mean IJK latency divided by mean candidate latency. The workspace uses best fit. At length 32 the paired MKN saving against IJK was 42.62 ms with a 95% interval from 26.77 to 58.47 ms. Savings averaged 41.74 and 43.50 ms in the two relative orders. The MKN saving against IKJ was 0.21 ms with an interval from −1.28 to 1.70 ms. MKN session means ranged from 4.87 to 11.10 ms. No sessions were removed.

At length 32, the two independent MKN products took 2.192 and 2.317 ms versus IKJ at 2.568 and 2.919 ms. MKN savings over IKJ had intervals of 143 to 610 and 86 to 1,117 µs. The corresponding MNK intervals included zero. With 37,748,736 conventional FLOPs per product, MKN delivered 17.22 and 16.29 effective GFLOPS. The combined isolated speedup of 8.74× predicts 7.28× by 1 / ((1−p) + p/S) for p = 0.9741. Measured MKN ratios were 6.90× direct, 6.62× allocating graph and 6.71× workspace. The model borrows an allocating operation fraction for all paths and assumes unchanged remaining costs. The isolated matrices have the same shapes but use fresh deterministic values. The model cannot predict scheduling, binding or allocation differences.

The uninstrumented allocating diagnostic at length 32 averaged 38.548 ms versus 38.755 ms with operation clocks and 38.770 ms through the graph. The differences of 0.207 and 0.222 ms also include lifetime and order effects. They do not isolate clock or dispatch costs. The paired FFN sessions are separate measurements.

## Shape and storage trade-offs

The 512×64 by 64×1 case reversed the result. IJK averaged 25.13 µs and IKJ 70.57 µs. All alternatives were slower, including packing. On the irregular 37×73×157 product IKJ averaged 66.90 µs and MKN 77.99 µs. At 127×131×129 the means were nearly tied at 304.73 and 305.00 µs. Tails are supported, with no universal speed penalty established. See the [layout discussion](cache-locality.md).

The explicit direct FFN path keeps two [snapshots](matmul-kernels.md) in addition to both source matrices. Each retained 2,359,296 FP32 bytes with zero padding and a 104-byte inline descriptor on this build. Added storage totals 4,718,800 bytes excluding allocator overhead. At length 32 preparing both took 1.555 ms. The warmed direct packed mean of 7.807 ms beats IJK at 51.353 ms, yet the strongest unpacked direct mean was MKN at 7.448 ms. The interval for MKN minus packed ran from −772 to +52 µs. At length one packed execution lost to IKJ by 163 µs on average. No tested FFN length established amortization against the fastest unpacked option.

For each control the model compares N times its mean with P + N times the packed mean, where P includes preparation and destruction. The grid cells show control total / packed total / packed per call, all in µs. The estimated crossover is ceil(P / mean saving) only when the saving interval is positive. This is a point estimate, without a confidence bound on the count. Against IJK the direct FFN estimates were 2, 1, 1 and 1 calls respectively. The fastest unpacked control was chosen by observed mean, so those comparisons are exploratory. When IJK itself wins it appears only once.

## Allocation controls

| Length | Best-fit scratch bytes | Allocating bytes per run | Warm workspace bytes per run |
|---|---:|---:|---:|
| 1 | 12,288 | 26,620 | 2,040 |
| 8 | 98,304 | 198,652 | 12,792 |
| 32 | 393,216 | 788,476 | 49,656 |
| 128 | 1,572,864 | 3,147,772 | 197,112 |

The separate stats_alloc worker matched 31 allocating requests and six warm requests across IJK, IKJ and both blocked orders with all three scratch assignment policies. The [binding and result controls](memory-benchmarks.md) explain all warm requests including one owned output payload. There were zero intermediate FP32 payload requests on these successful warmed calls. The standalone packed length-32 expansion into an existing destination also had zero allocations or reallocations. Direct packed FFN execution still creates ordinary eager tensors. Workspace construction and destruction averaged 223 µs at length 32 and were excluded from warm execution.

## Design and limits

Windows 11 build 26300 x86_64, Intel Core i5-12450H, Rust and Cargo 1.100.0, standard release profile, one application thread, no custom compiler flags. The source was 4d67571 plus local strict matrix kernels, runtime selection and experiment drivers. Primary processes inherited logical CPUs 0–11. Physical residence was unobserved. Rust release IR for Kernel::into_dest and the shared blocked panel body contained four-lane float multiplies and adds plus scalar tails. The assembly contained mulps and addps. Reference matmul_into IR showed scalar float multiply and add. Bounds failure paths remained in the reference and blocked bodies. This observation is specific to this build. It neither counts executed instructions nor separates compiler effects from locality.

* The profile took five rounds after one warm-up per length, in fixed instrumented, plain and graph order. The fraction divides both projection means by all seven operation means. The instrumented version retains intermediates longer.
* The matrix generator uses seed 42 and the upper 24 bits of the existing wrapping LCG (1664525, 1013904223), scaled to [−1,1). FFNs use the existing seed-42 Block generator and scaling. Input generation and verification were outside clocks. Each candidate overwrites the full logical output. Packed execution uses MKN panels prepared outside warm timing.
* Screening covered 160 order/tile combinations and two controls on three shapes. Each had one warm-up and three observations, reversing order and rotating the last sweep. The geometric mean of the three median latency ratios to IKJ selected one tile per order. Both chose BM 64, BN 128, BK 16 with scores 0.7795 MKN and 0.7842 MNK. BM 64 exceeded every screening M, so smaller tiles can realize identical effective extents. This ranking does not establish a unique optimum. The confirmation list was fixed before fresh measurements and included eleven unseen shapes.
* Each confirmation series used five fresh processes, reversing workload order on odd sessions. Matrix and FFN sessions ran separately. Variant order rotated by session and reversed between rounds. Each path had one warm-up and four measured rounds per session, yielding 20 matched observations and balanced relative order. Comparisons pair within a round, sometimes with intervening variants. Matrix batches used clamp(floor(500000 / FLOPs), 1, 256) calls. FFNs used one. FFN timings include returning an owned tensor and exclude its final drop. Setup measurements follow the variants. Preparation includes release of the new copy.
* Tables give means, medians, session means, paired savings and two-sided Student t intervals across five session means (four degrees of freedom). Positive saving favors the candidate. Relative order columns compare IJK before or after that candidate. Reduction is 100 × (1 − candidate/reference). Effective throughput divides 2MKN by elapsed nanoseconds, using only the two matrix products for FFN throughput. Sessions may be correlated and intervals are unadjusted for multiple comparisons.
* The separate Criterion grid uses ten flat samples, 15 ms warm-up and 30 ms smoke or 75 ms full target per case. Long cases extend sampling. Cold includes preparation and one product. Warm uses prepared storage. Allocating ratios use allocating IJK. Criterion mean intervals are its own bootstrap estimates. These independent samples provide descriptive shape coverage, separate from the paired conclusions.

## Placement and stride sensitivity

A separate [fixed-processor study](cpu-placement.md) compares individual physical cores and repeats both traversals with compiler vectorizers disabled in the kernel crate.

The Windows CPU set API reported two efficiency classes. Five fresh processes per class used the expansion at M = 32, alternating which mask ran first by session. With logical CPUs 0–7 allowed, IJK, IKJ and MKN averaged 20.742, 2.344 and 1.933 ms. With 8–11 allowed, they averaged 36.818, 3.750 and 3.764 ms. The large gain over IJK appeared in both groups. The smaller difference between IKJ and blocking varied with placement. These samples are separate from the unrestricted runs and do not identify the exact core used at each instant.

Criterion ran 297 cases across 26 distinct shapes. M = 8, K = 384, N = 1536 occurs in both the projection and stride groups. The second occurrence has suffix _2 and uses its own baseline. For N = 1535, 1536 and 1537 the MKN stride group means were 1.241, 1.060 and 1.161 ms. Around N = 512 the center was slower than either neighbor. Even the two nominally identical 1536 MKN cases yielded different ratios (7.86× and 11.66×) despite similar candidate means. This is one reason to use the paired series for inference.

## PowerShell reproduction

Use a populated Cargo cache, Windows Python with psutil and a fresh directory name. Screening and confirmation are separate. The confirmation workers retain the published tile choices even if another run ranks them differently.

~~~powershell
$env:CARGO_NET_OFFLINE = 'true'
cargo build --locked --release -p nova-kernels --examples
cargo build --locked --release -p nova-runtime --example projection_profile --example kernel_ffn --example memory_heap
cargo run --release -p nova-kernels --example matmul
python scripts/matmul_capture.py matrix-local screen
python scripts/matmul_capture.py matrix-local confirm
python scripts/matmul_capture.py matrix-local placement
foreach ($mode in 'smoke','full') {
    $env:NOVA_BENCH = $mode
    $env:CRITERION_HOME = (New-Item -ItemType Directory "target/matrix-local/$mode").FullName
    cargo bench --offline --locked -p nova-kernels --bench matmul
}
Remove-Item Env:CRITERION_HOME
python scripts/matmul_report.py target/matrix-local target/matrix-local/report.md
cargo rustc -p nova-kernels --release -- --emit=asm,llvm-ir
cargo rustc -p nova-reference --release -- --emit=asm,llvm-ir
~~~

The screen is capped at 1,944 calls including warm-ups. Confirmation uses 13 matrix shapes and four FFN lengths. The optional placement series uses the same first projection under each available Windows efficiency class. Full Criterion includes the 512 square case. Allow several minutes for the suite plus build time. CSV captures and compiler artifacts belong under target.
