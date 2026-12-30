# Parallel CPU benchmarks

The question is how much work a reusable pool can save on a fixed problem,
including the barriers between operations. The serial control uses the same
kernel, build, inputs, fusion policy, workspace strategy and processor mask.
Historical single-thread results are separate experiments.

## Method

Windows 11 x86-64, Intel Core i5-12450H (8 cores, 12 logical processors),
one 16 GiB memory module, Rust and Cargo 1.100 release defaults, generic target.
The runs used rayon-core 1.13.0, crossbeam-deque 0.8.8, crossbeam-epoch
0.9.21 and crossbeam-utils 0.8.23. The starting revision was 925af70 with
local pool, numerical dispatch, runtime, generator and measurement changes.
The hierarchical FP32 kernel uses eight lanes, a 2 × 16 microtile, 64 × 128
× 16 cache tiles and Mkn order unless marked Mnk. Matrix and FFN inputs
use a wrapping 32-bit linear congruential generator seeded with 42.
FFN dimensions are tokens × 384 × 1536 with two products,
biases, GELU, residual and normalization. Both executors reuse a best-fit
workspace and drop owned results inside the timed loop. Standalone products
reuse a destination. Tracing, compilation, pool construction and I/O are
outside warm timings.

* [Scaling CSV](parallel-scaling.csv) contains 281 configurations in two
  reversed sessions. [Placement CSV](parallel-placement.csv) contains 197
  configurations in six fresh sessions, with separate processes per processor
  mask and workload family. Length 47 was outside the initial screening set.
* Each case gets two warmups per path and four alternating paired blocks.
  Starting order and unrestricted worker traversal reverse across sessions.
  Each block averages one FFN or large product, 64 tiny products, or 2–64
  pointwise calls. The report uses the first occurrence of the repeated
  32-column control per process. No timing-based exclusions.
* Means and medians use process means. Savings are direct minus pool.
  CI columns give nominal two-sided 95% Student t half-widths in ns
  (paired differences for savings). Two-session intervals are exploratory.
  There is no multiple-comparison adjustment. OS load, boost, temperature
  and memory contention were uncontrolled.
* Speedup divides mean direct latency by mean pool latency. Efficiency divides
  speedup by requested workers. It measures scaling. CPU occupancy was unobserved.
  Throughput is reciprocal mean pool latency. Matrix GFLOP/s uses 2MKN
  operations per product and counts both FFN products only.
* Tasks, active workers and imbalance come from separate instrumented calls.
  Direct counts are fallbacks. Workspace is planned payload bytes, zero
  for standalone operations. Empty fields indicate unavailable measurements
  or unresolved payback. See [affinity and assignment](heterogeneous-scheduling.md).

## Strong scaling and confirmation

The screening table holds M = 32 fixed. The first product is 32 × 384 × 1536.
Each worker count has a fresh direct baseline. Tiles use grain 2. Products
force dispatch with threshold zero. The FFN and pointwise threshold is 1,024.

| Workers | First product speedup | Elementwise-fused FFN ms | FFN speedup |
| ---: | ---: | ---: | ---: |
| 1 | 1.07 | 4.343 | 0.92 |
| 2 | 1.70 | 4.162 | 1.06 |
| 3 | 2.35 | 2.182 | 2.45 |
| 4 | 2.48 | 1.345 | 2.56 |
| 6 | 2.50 | 1.698 | 2.07 |
| 8 | 2.14 | 1.620 | 2.05 |
| 10 | 1.90 | 1.738 | 1.95 |
| 12 | 2.00 | 1.857 | 2.18 |

The independent four-worker unrestricted runs produced smaller 32-token
gains. The following table uses only those six-session comparisons.

| Tokens | Direct ms | Pool ms | Saved ms ± 95% half-width | Speedup | Efficiency | Ideal model |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 3.912 | 2.016 | 1.897 ± 0.645 | 1.94× | 48.5% | 3.87× |
| 47 | 5.501 | 2.357 | 3.143 ± 0.448 | 2.33× | 58.3% | 3.97× |
| 128 | 13.667 | 4.806 | 8.861 ± 0.845 | 2.84× | 71.1% | 3.95× |

Pool means at 32 tokens were 1.367 and 1.322 ms in the original grid,
then 1.921, 1.903, 1.849, 2.768, 1.561 and 2.090 ms in confirmation.
Both starting orders show variation. A [separate repeat](parallel-repeat.csv)
of the full grid after adding a matrix-vector case gave 1.569 and 2.146 ms.
These sessions remain separate. The repeat is the current full command's
coverage. For 384 × 384 × 1, four workers took 180 versus 359 µs direct,
with a savings half-width of 622 µs. The gain is unresolved.

At 32 tokens the pool delivered 496 calls/s or 37.46 matrix GFLOP/s.
All four workers recorded work across 20 logical tasks, with mean imbalance
8.5%. The first and second standalone products went from 1.847 to 0.833
and 1.864 to 0.774 ms. At 32 × 384, Add, GELU, LayerNorm and Softmax had
ratios of 1.18×, 1.32×, 1.07× and 1.79×. Add and LayerNorm savings intervals
included zero.

The ideal column uses Amdahl's formula 1 / (1 − f + f/P). Four separate
serial profiles measured dispatch time divided by total FFN time, giving
f = 98.86%, 99.72% and 99.54%. Dispatch includes some validation. The model
assumes this entire fraction scales across equal processors without transfer,
queue, synchronization or bandwidth costs. The gap cannot identify a cause.

## Granularity, overhead and payback

* On one P processor the one-worker FFN took 3.628 versus 3.313 ms direct
  at 32 tokens, a loss of 0.315 ± 0.121 ms. For the four-worker first
  projection, plan construction averaged 33 ns, all-worker rendezvous
  38.5 µs and handle release 10.8 µs. Release does not time OS thread exit.
* Four workers on 2 × 4 × 8 took 3,267 ns versus 146 ns direct with one
  task. The 64³ and 256³ products yielded 0.66× and 3.27×. At M = 1,
  column grains 32/64/128/256/512 took 90.6/78.8/94.5/88.4/79.9 µs
  for the first product. The first four produce the same four ranges.
  Evidence for a single-row gain remains weak.
* At 32 × 384 × 1536, dynamic grains 1/2/4/8/16/32 gave 32/16/8/4/2/1
  tasks and 853/635/699/682/1,204/1,421 µs. At 128 rows a 64-row tile
  left two tasks and took 3.804 ms versus 1.920 ms with grain 2.
  For 32 rows, grain 1 gives 32 partial two-row microtiles per column
  group. Even grains give none. Each of these chunks is shorter than the
  64-row cache tile. At 128 rows, two aligned 64-row chunks have no row
  tails, while four 32-row chunks each have a short cache tile.
  Changing N from 1536 to 1535 shortened the row stride from 6,144 to
  6,140 bytes. Grain 1 slowed to 1,034 µs and grain 4 improved to 653 µs.
  Tail work and alignment also change. No cache-coherence counters were
  collected to attribute differences to false sharing.
* Mean four-worker FFN setup was 0.486/0.311/0.251 ms at 32/47/128 tokens.
  First executions took 2.227/2.551/6.236 ms. When the paired savings
  interval is positive, the CSV estimates break-even as the ceiling of
  mean setup divided by mean savings, with a minimum of one. All three
  estimates are one call. This model assumes resident inputs and workspace,
  excludes first-call effects, and omits compilation, calibration and binding
  to CPUs. No universal crossover or worker default follows.

The net_ns columns model N × warm savings less pool setup. Shared serial
preparation cancels. At 32 tokens with four workers, estimated net savings
at 1, 10, 100, 1,000 and 10,000 calls were 1.411, 18.483, 189.207,
1,896.443 and 18,968.805 ms. At eight workers they were 1.525, 18.264,
185.658, 1,859.594 and 18,598.957 ms against a different paired control.
Point estimates can be negative. Equal or slower execution cannot repay
positive setup. Unresolved timings leave the threshold blank.

## Fusion, generated code and allocation

At 32 tokens and four workers, unfused execution took 4.376 → 2.295 ms
(28 tasks), fused elementwise chains 3.912 → 2.016 ms (20), and projection
epilogues with all patterns enabled 4.928 → 2.131 ms (12). The task count
alone did not predict the lowest mean latency.

A separate executable compared all four paths in one process with 12
rotating blocks in each of six launches. At 32 tokens and four workers,
interpreted execution took 3.799 → 1.664 ms and generated Rust took
3.640 → 1.765 ms. Generated parallelism saved 1.875 ± 0.134 ms against
generated serial execution. The parallel interpreter minus generated
difference was −0.101 ± 0.185 ms, leaving the AOT advantage unresolved.
Pool creation averaged 0.210 ms. First calls in interpreted direct,
interpreted pool, generated direct and generated pool order averaged
4.311/2.095/4.403/1.693 ms. Warm throughput was 263/601/275/567 calls/s.
A separate generic native artifact with cached dependencies took 203 ms
to prepare and 1,902 ms to compile in one diagnostic run. These costs
are outside the in-process comparison.

A separate stats_alloc build counted process-wide requests over eight
warm calls. Pool creation including rendezvous requested 12,437 / 19,564 /
33,818 / 62,710 / 91,608 bytes for 1/2/4/8/12 workers. The context handle
occupied 64 bytes. Thread stacks, allocator rounding and resident pages
were unmeasured.

| Eight executions | Allocations | Requested bytes |
| --- | ---: | ---: |
| Standalone pooled product | 0 | 0 |
| Interpreted direct or pooled FFN | 48 | 397,120 |
| Generated direct FFN | 32 | 394,048 |
| Generated pooled FFN | 33 | 395,568 |

Counts matched across tested worker counts. Eight owned outputs account
for 393,216 bytes. Workspace payload stayed at 393,216 bytes with stable
capacities. No extra intermediate FP32 payload was observed. The extra
constant payload was zero because all seven inputs were bound at runtime.
The generated constant file contained only the eight-byte header. The
1,520 bytes in generated pooled execution were unattributed. Fixed-rate
metadata and optional tracing are outside this measurement.

## Reproduction

Use a populated offline Cargo cache. In a fresh PowerShell session, run the
following from the repository root. Choose unused result directories.
Windows placement scripts require Python with psutil and a supported
single processor group. The worker binding experiment requires thread
query and affinity rights on its own child.

```powershell
cargo build --offline --release -p nova-runtime --example assigned --example parallel_ffn -p nova-parallel --example parallel_matmul
python scripts/parallel_study.py target/screening --mode screening
python scripts/parallel_study.py target/grid --mode full --sessions 2
python scripts/parallel_report.py target/grid target/grid.csv
python scripts/parallel_study.py target/check --mode confirmation --sessions 6
python scripts/parallel_report.py target/check target/check.csv
python scripts/parallel_assignment.py target/fixed
cargo run --offline --release -p nova-codegen --example parallel_native -- full
$q = cargo run --offline --release -p nova-codegen --example parallel_suite
cargo build --offline --release --manifest-path "$q/Cargo.toml" --target-dir target/paired
1..6 | ForEach-Object { & ./target/paired/release/native_model.exe 4 }
cargo build --offline --release --manifest-path "$q/Cargo.toml" --target-dir target/paired --features heap
1,2,4,8,12 | ForEach-Object { & ./target/paired/release/native_model.exe $_ }
```

The suite prints interpreted direct, interpreted pool, generated direct and
generated pool columns in that order. Fixed assignment prints equal,
calibrated and stealable columns. Sessions use independent child processes.
For [numerical checks](validation.md) and portable benchmark runs, use the
Rust commands without the placement scripts. The examples also accept
`NOVA_BENCH` values smoke, validation, screening, confirmation and full.
`NOVA_WORKERS` selects one explicit count.

```powershell
$previous = $env:NOVA_BENCH
try {
    $env:NOVA_BENCH = 'smoke'
    cargo bench --offline --workspace
    $env:NOVA_BENCH = 'full'
    cargo bench --offline -p nova-parallel --bench parallel
} finally {
    $env:NOVA_BENCH = $previous
}
```
