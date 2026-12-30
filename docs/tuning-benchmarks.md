# CPU strategy selection experiments

Can a short search improve on a manually selected implementation, and
how many calls would recover its cost? Results below describe a single
Windows 11 x86-64 laptop with an i5-12450H, four performance cores, four
efficiency cores, twelve logical processors and 16 GiB memory. The main
study used the unrestricted 12-processor mask. Rust and Cargo 1.100,
stable release defaults, no extra target flags. Runtime detection found
SSE2, AVX, AVX2 and FMA. Of those, the compiler targeted SSE2.
The checkout started from 608c30d with the tuning crate and optional
generated driver arguments added locally. [Previous parallel measurements](parallel-benchmarks.md)
remain a separate dataset.

## Protocol

Three fresh processes used seeds 42, 43 and 44, rotating the algorithm order
and reversing population evaluation order in the middle session. Each used
the same 15 development workloads and four predeclared held-out workloads.
These included the forward and reverse FFN projections, square products
at 64, 128 and 256, two shared-output chains, and whole FFNs. Across the
19 workloads there were 274 distinct workload/configuration pairs per
process. No affinity changes occurred in this study.

The [harness](../crates/nova-tune/examples/compare_search.rs) uses a reduced
common domain of 4–18 canonical choices per workload. The fixed control
uses four workers, two-row tiles, threshold 1,024, a hierarchical 8-lane
2 × 16 kernel with 64 × 128 × 16 cache tiles and Mkn traversal, best fit
and elementwise fusion where applicable. The direct baseline removes the
pool. The heuristic uses only static features. On a tiny chain the control
itself resolves to direct execution. No identity is inferred from timing.

Each candidate uses the same input bindings, operation order, owned
outputs and workspace lifecycle. Seed 42 drives screening. Validation
compares against direct reference FP32 outputs before warmup. The winning
screening ID faces the control with input seed 43 plus the search seed,
alternating eight paired blocks. Both arms must pass exact comparison.
A selected configuration is reloaded and checked with seed 93. Separately,
every candidate receives validation, one warmup and four timed executions
with seed 2027. Their medians supply independent evaluation labels. These
labels never enter that workload's search. The evaluation is a separate
phase within each process. Individual blocks are dependent observations.

The equal-measurement comparison gave each search 24 screening calls
plus 16 confirmation calls. Random and guided normally visited eight
candidates three times each. Halving normally measured six twice and
three survivors four times each. Smaller domains changed allocation.
The time-capped comparison instead allowed 200 ms on 64³ and 1,200/3,000
ms on 32/128 tokens, with secondary ceilings of 64 distinct candidates
and 400 calls. Screening reserved 30% of elapsed time for confirmation.
Seventeen partial screening trials stopped at their admission deadline.
Their partial samples remain in the histories and received no rank.
All 27 time-capped searches completed confirmation.

## How often did a result transfer?

[Per-search results](tuning-selection.csv) include all 198 searches,
including slower choices. Regret is the independently evaluated latency
of the applied selection divided by the fastest evaluated median for that
workload and session, minus one. This minimum is optimistic under timing
noise and is restricted to the enumerated population. It is unavailable
to the search. Each row below averages equally over workload/session pairs.
The two budgets cover different workload sets.

| Budget | Policy | Searches | Mean calls | Mean search ms | Mean regret | Accepted | Faster on evaluation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Measurement | Random | 57 | 40 | 370.5 | 50.3% | 6 | 5 |
| Measurement | Halving | 57 | 40 | 371.8 | 48.7% | 12 | 11 |
| Measurement | Guided | 57 | 40 | 383.5 | 43.7% | 14 | 13 |
| Time | Random | 9 | 135.0 | 1,245.4 | 40.8% | 1 | 0 |
| Time | Halving | 9 | 75.3 | 1,248.9 | 37.0% | 1 | 1 |
| Time | Guided | 9 | 141.0 | 1,238.1 | 40.8% | 3 | 2 |

Guided search had lower mean regret at 40 calls. Its session means were
60.9%, 34.1% and 36.0%, compared with random's 67.3%, 43.9% and 39.5%.
Halving had lower mean regret under time caps. Three sessions and changed
ranking across budgets provide weak evidence for a general preference.
The guided fits and acquisition scoring together averaged 0.86 ms per
fixed-budget search. Search time includes space validation, numerical
preparation, oracle, validation, warmup, model, timings, disk checkpoints
and confirmation. Hardware detection and initial request-list construction
are outside this interval. No slow sessions were removed.

Random, halving and guided visited an ID within 5% of the evaluation
minimum in 43, 36 and 49 of 57 fixed-budget searches. Among those successes
the first such visits averaged 4.05, 3.31 and 4.71 trials. At 10% the counts
were 46, 40 and 51. A visit alone does not imply selection. The report
script exports discovery and evaluation best-so-far by trial and elapsed
time, plus failure and round information.

## Whole-program latency and transfer

Values are means of three independent evaluation medians in ms for the
40-call experiment. H denotes the static heuristic. Fixed is the matched
control. A search that declines the challenger uses Fixed.

| Tokens | Direct | Fixed | H | Random | Halving | Guided | Fastest observed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.388 | 0.455 | 0.388 | 0.432 | 0.418 | 0.344 | 0.302 |
| 8 | 1.940 | 1.208 | 1.208 | 1.208 | 1.208 | 1.208 | 0.761 |
| 32 | 6.476 | 4.661 | 4.661 | 4.661 | 4.257 | 4.661 | 2.941 |
| 128 | 28.978 | 10.733 | 10.733 | 10.733 | 10.733 | 10.733 | 8.418 |

At 32 tokens only one of nine fixed-budget searches switched, to six
workers. At 128 all nine retained the control. The four-worker control
at 32 varied from 4.191 to 5.577 ms across sessions. Results differ from
earlier parallel studies with different measurement boundaries. No
frequency, thermal, cache or memory-bandwidth cause was established.

Held-out predictions were frozen before fresh searches. Nearest uses
minimum L1 distance on M,K,N in the same template and transfers a prior
guided choice. Model selects the minimum predicted latency with no
measurement of the new shape. All columns use measured evaluation time.

| Held-out shape | Fixed | H | Nearest | Model | Fresh random | Fresh halving | Fresh guided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19 × 383 × 769 | 0.591 | 0.591 | 0.591 | 0.497 | 0.621 | 0.591 | 0.591 |
| 53 × 511 × 1025 | 2.772 | 2.772 | 2.874 | 2.908 | 2.772 | 2.772 | 2.680 |
| FFN 13 | 3.362 | 3.362 | 3.362 | 1.870 | 3.362 | 3.362 | 3.362 |
| FFN 73 | 8.487 | 8.487 | 8.487 | 7.460 | 8.487 | 8.487 | 7.780 |

### Prediction quality

[Prediction results](tuning-prediction.csv) use the [grouped splits](cost-model.md).
Metrics are means of workload/session metrics. Errors in the first two
columns are ms. MdAPE averages the per-group median absolute percentage
errors. Rank correlation omits undefined groups. Recall uses k up to three.

| Split | Predictions | MAE | RMSE | Absolute log error | MdAPE | Spearman | Recall | Choice regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Known shape, excluded IDs | 174 | 1.292 | 1.645 | 0.494 | 146.8% | 0.668 | 81.1% | 14.1% |
| New matrix shape | 96 | 0.976 | 1.143 | 0.501 | 37.4% | 0.707 | 50.0% | 15.3% |
| New FFN length | 108 | 1.659 | 2.180 | 0.256 | 22.7% | 0.527 | 27.8% | 33.4% |
| Matrix training only, new FFNs | 108 | 3.892 | 4.319 | 1.112 | 66.0% | 0.626 | 55.6% | 27.0% |

Tiny chain groups had extreme percentage errors, reaching 2,233%. Three
single-candidate test groups had undefined rank correlation. Matrix-only
transfer to FFNs had high latency error despite useful rank information.
The entire dataset comes from one CPU. These results cannot test hardware
generalization.

## Resources and profitability

[Observed Pareto sets](tuning-pareto.csv) use the latest successful
screening median per ID, planned workspace bytes and setup ns. One point
dominates another only if no objective is worse and at least one is better.
For example, in the seed 42 random FFN-32 search, elementwise fusion
took 2.234 ms with 393,216 workspace bytes and 0.414 ms setup.
Projection fusion took 4.395 ms with 245,760 bytes and 0.364 ms setup.
Both survived. Lower workspace did not imply lower latency. The frontier
uses point estimates and changes with sampling noise.

For N calls, modeled net saving equals N times the evaluated warm saving
plus baseline setup minus tuned preparation. Cold cost includes the full
search and the selected setup. Reuse instead includes lookup, compatibility
checks, decision reconstruction and selected setup. Input generation and
hardware inspection are shared. Loading and preparing the cached choice
averaged 14.43/13.93/13.55 ms for random/halving/guided at 40 calls.
This includes reconstructing query history for compatibility.

| Calls | 1 | 10 | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Positive modeled net, cold out of 171 | 0 | 0 | 0 | 9 | 27 | 29 | 29 |
| Positive modeled net, cached out of 171 | 0 | 5 | 11 | 26 | 28 | 29 | 29 |

These counts are extrapolations from noisy observations. They cannot
establish a reliable crossover. Equal or slower warm execution cannot
repay positive incremental cost. A positive gain would need at least the
ceiling of incremental preparation divided by the saving, bounded below
by one call.

## Replay controls

The separate replay example reads the unrestricted, elementwise FFN-32
pool means for eight worker counts from the historical scaling CSV. It
reveals only requested labels, repeating the same aggregate for each
requested block. A separate repeat CSV evaluates the result. All three
algorithms chose four workers across 24 seeds each. The repeat favored
ten, yielding 22.8% regret for all policies. The aggregate has no new
within-candidate fidelity information for halving. Query counts cannot
be interpreted as elapsed CPU search time.

On a separate synthetic surface, 32 candidates include flat regions,
interactions, an invalid ID, heterogeneous costs, deterministic noise and
outliers. Exhaustive ground truth puts the unique minimum at ID 19.
Random, halving and guided found it in 7, 3 and 2 of 24 seeds respectively.
Mean regrets were 80.0%, 80.8% and 80.0%. These tests isolate search
behavior and supply no live latency estimates.

## Independent follow-ups

Two comparisons froze the strategy after discovery. Each used six fresh
processes with distinct input seeds, two verified warmups per arm and
twelve alternating pairs per process. The unit of analysis is the process
mean paired difference. Half-widths use a two-sided nominal 95% Student
t interval with five degrees of freedom. [Session means](tuning-confirmation.csv)
are separate from the screening and transfer results.

| Workload | Fixed ms | Challenger ms | Saved ms ± half-width |
| --- | ---: | ---: | ---: |
| 128 × 384 × 1536, four versus eight workers | 1.784 | 1.712 | 0.071 ± 0.163 |
| FFN 32, four Mkn versus ten Mnk workers | 1.912 | 1.787 | 0.126 ± 0.284 |

Eight workers were chosen by guided search on the product in two of three
sessions. The ten-worker FFN came from a separate full-domain example
search with 125 distinct candidates after removing 151 duplicates. Both
follow-up intervals include zero. Neither establishes a profitable reuse
threshold. In particular, the diagnostic 761-call FFN estimate from its
original paired comparison is unreliable.

### Placement

Three additional guided FFN-32 searches per CPU class used alternating
child order, seeds 42–44 and four eligible processors per class. The
controller read back each child's mask before startup and checked it
against the recorded process mask. Windows reported one representative
per P core at 0, 2, 4, 6 and E processors at 8–11. The runtime detected
four eligible workers in each child. Results describe allowed sets,
without assigning specific tasks to CPUs.

| Mask | Control means by session, ms | Changed choices |
| --- | --- | --- |
| P | 2.094 / 2.071 / 2.016 | Four dynamic workers with grain 4 and Mnk, then three tiled workers with Mkn. The third retained the control. |
| E | 2.778 / 2.522 / 2.179 | All three retained the control. |

The two P-session challengers measured 1.779 and 1.507 ms in confirmation.
These are within-run results. No cross-mask cache reuse or automatic
weighted assignment was attempted.

### Selected program and recovery

In the broader FFN search, ten tiled workers with Mnk traversal passed the
within-run rule at 1.211 ms versus 1.550 ms for the four-worker
control. Both used 2 × 16 register blocking, 64 × 128 × 16 cache tiles
and elementwise fusion. The selected program compiled offline in 1,794 ms
with shared dependencies, plus 168 ms for preparation. The executable was
new. Six launches each verified seed 327 against the serial oracle. In
alternating order, eight-call means averaged 4.229 ms for interpreted
execution and 1.761 ms for generated execution. Native input load, pool
setup, workspace setup and first call averaged 12.784, 0.629, 0.073 and
3.127 ms. The warm region excludes file I/O and launch overhead. Separate
executables, input seeds and timing regimes limit comparison with the
other studies. The deployment result does not establish which generated
configuration is best.

A separate 32 × 384 × 1536 run stopped after three trials, taking 91.2 ms.
The next launch preserved them and completed the remaining five plus
confirmation in 116.2 ms. The third invocation validated the completed
record in 1.82 ms without new trials. The instrumented cumulative search
clock excludes checkpoint writes at segment boundaries. Fresh session
starts can repeat fixture preparation.

## Reproduction in PowerShell

Run from the repository root with a populated offline Rust cache. The
examples default to isolated files under target. Use fresh directories
for independent sessions. Rerunning a checkpoint path can reuse completed
results. Set NOVA_DRY_RUN only for the two individual tuning examples.

```powershell
cargo test --workspace --offline --locked
cargo test --workspace --offline --release -- --include-ignored
cargo build --offline --release -p nova-tune --examples
cargo run --offline --release -p nova-tune --example tune_matmul
cargo run --offline --release -p nova-tune --example tune_ffn
cargo run --offline --release -p nova-tune --example compare_search
cargo run --offline --release -p nova-tune --example replay
```

For fresh native comparison, pass search seed, maximum unique candidates,
a new record path and the native switch. A single selected program has
a 180-second compilation timeout. Use the same arguments without the last
switch for a cache check. A version change requires a fresh path.

```powershell
cargo run --offline --release -p nova-tune --example tune_ffn -- 42 8 target/ffn-case.json native
cargo run --offline --release -p nova-tune --example tune_ffn -- 42 8 target/ffn-case.json
100..105 | ForEach-Object { & ./target/release/examples/confirm_strategy.exe $_ }
110..115 | ForEach-Object { & ./target/release/examples/confirm_strategy.exe $_ ffn }
$oldPause = $env:NOVA_PAUSE_AFTER
try {
    $env:NOVA_PAUSE_AFTER = '3'
    & ./target/release/examples/tune_matmul.exe 42 8 target/resume-case.json
    Remove-Item Env:NOVA_PAUSE_AFTER
    & ./target/release/examples/tune_matmul.exe 42 8 target/resume-case.json
    & ./target/release/examples/tune_matmul.exe 42 8 target/resume-case.json
} finally {
    $env:NOVA_PAUSE_AFTER = $oldPause
}
```

The benchmark accepts smoke, validation, quick, confirmation, full and
research. Validation combines the smoke workload with the separate tests
above. Quick runs two products and an eight-token FFN. Confirmation runs
a small square product, two FFNs and the held-out set. Research and full
run the complete comparison. Seeds and directories are per process.

```powershell
$old = $env:NOVA_BENCH, $env:NOVA_SEED, $env:NOVA_RESULTS
try {
    $env:NOVA_BENCH = 'smoke'
    $env:NOVA_RESULTS = "$PWD/target/study-smoke"
    cargo bench --offline -p nova-tune --bench tuning
    $env:NOVA_BENCH = 'full'
    foreach ($seed in 42,43,44) {
        $env:NOVA_SEED = "$seed"
        $env:NOVA_RESULTS = "$PWD/target/study-$seed"
        cargo bench --offline -p nova-tune --bench tuning
        if ($LASTEXITCODE) { throw "Study failed" }
    }
} finally {
    $env:NOVA_BENCH, $env:NOVA_SEED, $env:NOVA_RESULTS = $old
}
python scripts/tuning_report.py target/summary target/study-42 target/study-43 target/study-44
python scripts/tuning_placement.py target/placement
```

Python 3.10+ is optional for CSV aggregation. The Windows child placement
experiment also uses psutil and requires two identifiable classes with
at least four physical cores each in one processor group. Runtime tuning,
record reuse, prediction and native execution run in Rust.
