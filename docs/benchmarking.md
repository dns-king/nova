# Benchmark protocol

Use the same locked dependencies, CPU, power settings and build flags for comparisons. Record the Git revision and relevant local edits when available. Close unrelated workloads, keep power supply consistent and record any affinity settings. Windows may migrate the benchmark thread between cores. No affinity, frequency or cache controls are applied by NOVA.

## PowerShell reproduction

Run after fetching the locked packages. Use a fresh directory for each full sweep to avoid mixing older measurements into the report.

~~~powershell
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,OSArchitecture
rustc -Vv
cargo -V
Get-ChildItem Env: | Where-Object Name -Match 'RUSTFLAGS|CARGO_PROFILE'
if (Test-Path .git) { git rev-parse HEAD; git status --short }
cargo bench --workspace --offline --locked --no-run
$env:CRITERION_HOME = Join-Path $PWD ("target/run-" + [guid]::NewGuid().ToString('N'))
$env:NOVA_BENCH = 'smoke'
cargo bench --offline --locked -p nova-reference --bench baseline
$env:NOVA_BENCH = 'full'
cargo bench --offline --locked -p nova-reference --bench baseline
python scripts/report.py $env:CRITERION_HOME target/results.md
~~~

The final export uses Python's standard library. Criterion stores per-workload measurements under group/id/new. The report reads estimates.json, sample.json and benchmark.json, checks for 43 rows of 20 samples and uses the mean and median estimates. Criterion's console may display a regression slope instead. A full run replaces overlapping smoke results in new. Ignore Criterion comparisons between modes. To run a subset, append a name filter such as `-- matmul/32x384x1536` to the cargo bench command. Subsets do not generate a full report.

## Sampling and input generation

Criterion 0.5 runs optimized bench builds with black-boxed inputs and outputs. Smoke mode uses 100 ms warm-up, 200 ms measurement target and 10 samples on nine workloads. Full mode (default) uses 500 ms warm-up, 1.5 s target and 20 samples per workload. Criterion increases collection time when needed to reach the sample count, especially on large matrix products. These are finite grids with bounded tensor dimensions and no adaptive workload growth. The measurement target is not a wall-clock timeout. Bootstrap 95% intervals describe sampling variation within one run. They do not bound machine-to-machine or day-to-day variation.

The generator resets to unsigned 32-bit state 42 for each input set. Before emitting a value it updates state to (1664525 × state + 1013904223) modulo 2³². The upper 24 bits divided by 2²³ minus one give FP32 values in [−1,1). Fill in row-major order. Ordinary benchmark inputs use unit scale. The block draws X, W1, b1, W2, b2 in that order. Weight scales are √(3 / fan-in), bias scales are 0.01 and X uses unit scale. Gamma is ones and beta zeros. This keeps typical activations moderate.

## Workload grid

| Group | Dimensions in report | Smoke |
|---|---|---|
| add, mul, relu, gelu | vector lengths 1024, 16384, 65536, 262144, 1048576. Binary shapes match | 1024 |
| matmul | M×K×N with equal sides 32, 64, 128, 256 | 32³ |
| matmul projections | M×384×1536 for M = 1, 8, 32, 128 and 32×1536×384 | 1×384×1536 |
| softmax, layer_norm | M×384 for M = 1, 8, 32, 128 and 32×1536, last axis | 1×384 |
| ffn | sequence S = 1, 8, 32, 128 with hidden H = 384 and intermediate D = 1536 | 1 |

The block computes H1 = GELU(XW1 + b1), Z = H1 W2 + b2, Y = LayerNorm(Z + X). The parameter count is 2HD + D + 3H. Inputs and parameters are allocated and generated before timing. Each timed call includes structural validation, output allocation, eager temporary tensors, computation and destruction of the returned result. The example times a single forward call ending before checksum and output destruction.

## Interpretation

Output throughput counts final elements per second. Effective matrix GFLOP/s = 2MKN / (mean seconds × 10⁹) uses a conventional arithmetic count. No hardware instructions were counted. Rust may auto-vectorize scalar code. No explicit SIMD, parallel kernels or external matrix libraries are used.

Each FP32 value contributes four logical bytes. Input sizes include both operands or all affine parameters where applicable. The block creates three S×D temporaries (projection, bias sum, GELU) and three S×H temporaries (projection, bias sum, residual). The table sums their payloads even when lifetimes do not overlap. Standalone kernels allocate no extra full tensors. Metadata, allocator overhead, stack and code are excluded. These figures cannot establish peak process memory, memory traffic, bandwidth or cache misses.

## Graph measurements

Use the [graph protocol](graph-benchmarks.md) for fresh paired comparisons. It has separate Criterion directories, collection targets and a dedicated reporting script. The 43-row report above covers the eager harness alone.
